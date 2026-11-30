// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Hussain Khan and contributors
// Portable Verilog-2001 controller for a 16-bit single-data-rate SDRAM (siliconize/boards/sdram.py computes the
// parameters from the board's clock and the chip's datasheet timing: siliconize.boards.sdram.parameters).
//
// One command moves a burst of 8 words (16 bits each) at burst address `cmd_addr` (word address / 8), laid out
// {row, bank, column[COL_BITS-1:3]}.  The controller keeps the last row open (open page: consecutive bursts of one
// row cost no ACTIVATE), closes it before a refresh or another row, and refreshes by itself.
//
//   write: cmd_valid & cmd_we; `wr_take` is high in the 8 cycles in which the controller consumes `wr_data` (the first
//          one together with the WRITE command, so `wr_data` must follow `wr_take` combinationally)
//   read:  cmd_valid & !cmd_we; a fixed time later 8 cycles of `rd_valid` with `rd_data`
//   `cmd_ready` is high when the controller is idle and may issue a command; a command is accepted when cmd_valid & cmd_ready.
//   `ready` is high once the power-up sequence (PRECHARGE ALL, INIT_REFS x AUTO REFRESH, MODE REGISTER SET: burst length 8,
//   sequential, CAS latency CL) is done.
//
// Clocking: the chip's clock pin is the inverted `clk` (`sdram_clk`), so the chip samples a command in the middle of
// the cycle after the one that drove it and read data arrives half a cycle before the controller samples it: no PLL
// phase shift is needed at the 50-100 MHz of the boards here.  The inversion is one gate on the clock output.
module siliconize_sdram #(
    parameter BA_BITS = 2,
    parameter ROW_BITS = 13,           // at least 11 (A10 is the PRECHARGE ALL flag)
    parameter COL_BITS = 9,            // at most 10, at least 4
    parameter CL = 3,                  // CAS latency, 2 or 3 clocks
    parameter INIT_CYCLES = 5000,      // power-up wait (100 us)
    parameter INIT_REFS = 2,           // AUTO REFRESH commands of the power-up sequence
    parameter RP = 2,                  // clocks: PRECHARGE -> next command
    parameter RCD = 2,                 //         ACTIVATE -> READ/WRITE
    parameter RAS = 3,                 //         ACTIVATE -> PRECHARGE
    parameter RFC = 4,                 //         AUTO REFRESH -> next command
    parameter WR = 2,                  //         last write data -> PRECHARGE
    parameter REFI = 390               // clocks between AUTO REFRESH commands (64 ms / rows, with margin)
) (
    input  wire                                 clk,
    input  wire                                 rst,
    input  wire                                 cmd_valid,
    output wire                                 cmd_ready,
    input  wire                                 cmd_we,
    input  wire [BA_BITS+ROW_BITS+COL_BITS-4:0] cmd_addr,
    output wire                                 wr_take,
    input  wire [15:0]                          wr_data,
    output reg                                  rd_valid,
    output reg  [15:0]                          rd_data,
    output wire                                 ready,
    // the chip
    output wire                                 sdram_clk,
    output wire                                 sdram_cke,
    output wire                                 sdram_cs_n,
    output wire                                 sdram_ras_n,
    output wire                                 sdram_cas_n,
    output wire                                 sdram_we_n,
    output wire [BA_BITS-1:0]                   sdram_ba,
    output wire [ROW_BITS-1:0]                  sdram_a,
    output wire [1:0]                           sdram_dqm,
    inout  wire [15:0]                          sdram_dq
);
    localparam [3:0] CMD_NOP = 4'b0111, CMD_ACT = 4'b0011, CMD_RD = 4'b0101, CMD_WR = 4'b0100,
                     CMD_PRE = 4'b0010, CMD_REF = 4'b0001, CMD_MRS = 4'b0000;
    localparam [2:0] S_POWER = 3'd0, S_PRE = 3'd1, S_INIT = 3'd2, S_IDLE = 3'd4, S_DO = 3'd5;
    localparam CW = 16;                                  // timer width (all timer values < 65536)
    localparam [CW-1:0] BURST_GAP = 7;                   // a burst of 8: the next column command 8 clocks later
    localparam [CW-1:0] RD_TO_WR = CL + 8;               // READ -> WRITE: the chip's data has left the bus
    localparam [CW-1:0] T_RP = RP - 1, T_RCD = RCD - 1, T_RAS = RAS - 1, T_RFC = RFC - 1;
    localparam [CW-1:0] T_WR_GAP = BURST_GAP + WR;
    localparam [ROW_BITS-1:0] ALL_BANKS = 1 << 10;       // A10: PRECHARGE ALL
    localparam [ROW_BITS-1:0] MODE = {{(ROW_BITS-7){1'b0}}, CL[2:0], 1'b0, 3'b011};   // CL, sequential, burst length 8

    reg [2:0]    state;
    reg [3:0]    cmd;                                    // {cs_n, ras_n, cas_n, we_n}
    reg [BA_BITS-1:0]  ba_r;
    reg [ROW_BITS-1:0] a_r;
    reg [CW-1:0] tmr, pre_tmr, wr_tmr;                   // clocks until a command / PRECHARGE / WRITE may be issued
    reg [CW-1:0] init_cnt, ref_cnt;
    reg [7:0]    init_refs;
    reg          ref_due;
    reg          open_v;
    reg [BA_BITS-1:0]  open_ba;
    reg [ROW_BITS-1:0] open_row;
    reg          we_q;
    reg [BA_BITS-1:0]  ba_q;
    reg [ROW_BITS-1:0] row_q;
    reg [COL_BITS-1:0] col_q;
    reg [2:0]    wr_beats;                               // write data beats still to come after the first
    reg          wr_active;
    reg [15:0]   dq_out;
    reg          dq_oe;
    reg [CL:0]   rd_dly;                                 // rd_dly[i] is set i clocks after a READ was issued
    reg [3:0]    rd_cnt;

    wire hit = open_v && ba_q == open_ba && row_q == open_row;
    wire do_now = state == S_DO && tmr == 0;
    wire issue_wr = do_now && hit && we_q && wr_tmr == 0;
    wire issue_rd = do_now && hit && !we_q;

    assign cmd_ready = state == S_IDLE && tmr == 0 && !ref_due;
    assign ready = state == S_IDLE || state == S_DO;
    assign wr_take = issue_wr || wr_active;
    assign sdram_clk = ~clk;
    assign sdram_cke = 1'b1;
    assign {sdram_cs_n, sdram_ras_n, sdram_cas_n, sdram_we_n} = cmd;
    assign sdram_ba = ba_r;
    assign sdram_a = a_r;
    assign sdram_dqm = 2'b00;
    assign sdram_dq = dq_oe ? dq_out : 16'bz;

    // {row, bank, column of the burst}
    wire [COL_BITS-4:0] burst_col = cmd_addr[COL_BITS-4:0];
    wire [BA_BITS-1:0]  burst_ba  = cmd_addr[COL_BITS-4+BA_BITS:COL_BITS-3];
    wire [ROW_BITS-1:0] burst_row = cmd_addr[BA_BITS+ROW_BITS+COL_BITS-4:COL_BITS-3+BA_BITS];

    always @(posedge clk) begin
        if (rst) begin
            state <= S_POWER;
            cmd <= CMD_NOP;
            ba_r <= {BA_BITS{1'b0}}; a_r <= {ROW_BITS{1'b0}};
            init_cnt <= INIT_CYCLES;
            init_refs <= 8'd0;
            tmr <= 0; pre_tmr <= 0; wr_tmr <= 0;
            ref_cnt <= REFI; ref_due <= 1'b0;
            open_v <= 1'b0; open_ba <= {BA_BITS{1'b0}}; open_row <= {ROW_BITS{1'b0}};
            we_q <= 1'b0; ba_q <= {BA_BITS{1'b0}}; row_q <= {ROW_BITS{1'b0}}; col_q <= {COL_BITS{1'b0}};
            wr_beats <= 3'd0; wr_active <= 1'b0; dq_out <= 16'h0000; dq_oe <= 1'b0;
            rd_dly <= {(CL+1){1'b0}}; rd_cnt <= 4'd0; rd_valid <= 1'b0; rd_data <= 16'h0000;
        end else begin
            cmd <= CMD_NOP;
            if (tmr != 0) tmr <= tmr - 1'b1;
            if (pre_tmr != 0) pre_tmr <= pre_tmr - 1'b1;
            if (wr_tmr != 0) wr_tmr <= wr_tmr - 1'b1;
            // refresh interval timer
            if (ref_cnt == 0) begin
                ref_cnt <= REFI;
                if (state == S_IDLE || state == S_DO) ref_due <= 1'b1;
            end else ref_cnt <= ref_cnt - 1'b1;
            // read data: the chip drives a burst CL clocks after the READ; sampled one clock later (inverted chip clock)
            rd_dly <= {rd_dly[CL-1:0], issue_rd};
            if (rd_dly[CL]) rd_cnt <= 4'd7;
            else if (rd_cnt != 0) rd_cnt <= rd_cnt - 1'b1;
            rd_valid <= rd_dly[CL] || rd_cnt != 0;
            rd_data <= sdram_dq;
            // write data
            dq_oe <= wr_take;
            if (wr_take) dq_out <= wr_data;
            if (issue_wr) begin
                wr_active <= 1'b1;
                wr_beats <= 3'd7;
            end else if (wr_active) begin
                wr_beats <= wr_beats - 1'b1;
                if (wr_beats == 3'd1) wr_active <= 1'b0;
            end
            case (state)
                S_POWER: begin
                    if (init_cnt == 0) begin
                        cmd <= CMD_PRE; a_r <= ALL_BANKS; tmr <= T_RP; state <= S_PRE;
                    end else init_cnt <= init_cnt - 1'b1;
                end
                S_PRE: if (tmr == 0) begin
                    cmd <= CMD_REF; tmr <= T_RFC; init_refs <= 8'd1; state <= S_INIT;
                end
                S_INIT: if (tmr == 0) begin
                    if (init_refs == INIT_REFS) begin
                        cmd <= CMD_MRS; ba_r <= {BA_BITS{1'b0}}; a_r <= MODE; tmr <= 2; state <= S_IDLE;   // tMRD = 2 clocks
                    end else begin
                        cmd <= CMD_REF; tmr <= T_RFC; init_refs <= init_refs + 8'd1;
                    end
                end
                S_IDLE: if (tmr == 0) begin
                    if (ref_due) begin
                        if (open_v) begin
                            if (pre_tmr == 0) begin
                                cmd <= CMD_PRE; a_r <= ALL_BANKS; open_v <= 1'b0; tmr <= T_RP;
                            end
                        end else begin
                            cmd <= CMD_REF; ref_due <= 1'b0; tmr <= T_RFC;
                        end
                    end else if (cmd_valid) begin
                        we_q <= cmd_we; ba_q <= burst_ba; row_q <= burst_row; col_q <= {burst_col, 3'b000};
                        state <= S_DO;
                    end
                end
                S_DO: if (tmr == 0) begin
                    if (hit) begin
                        if (!we_q) begin
                            cmd <= CMD_RD; ba_r <= ba_q; a_r <= {{(ROW_BITS-COL_BITS){1'b0}}, col_q};
                            tmr <= BURST_GAP; pre_tmr <= BURST_GAP; wr_tmr <= RD_TO_WR; state <= S_IDLE;
                        end else if (wr_tmr == 0) begin
                            cmd <= CMD_WR; ba_r <= ba_q; a_r <= {{(ROW_BITS-COL_BITS){1'b0}}, col_q};
                            tmr <= BURST_GAP; pre_tmr <= T_WR_GAP; state <= S_IDLE;
                        end
                    end else if (open_v) begin
                        if (pre_tmr == 0) begin
                            cmd <= CMD_PRE; a_r <= ALL_BANKS; open_v <= 1'b0; tmr <= T_RP;
                        end
                    end else begin
                        cmd <= CMD_ACT; ba_r <= ba_q; a_r <= row_q;
                        open_v <= 1'b1; open_ba <= ba_q; open_row <= row_q;
                        tmr <= T_RCD; pre_tmr <= T_RAS;
                    end
                end
                default: state <= S_POWER;
            endcase
        end
    end
endmodule
