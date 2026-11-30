// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Hussain Khan and contributors
// Behavioural 16-bit SDR SDRAM for simulation (written for siliconize, not derived from a vendor model).  Not
// synthesizable.  It stores data and checks what a controller must get right; every violation is counted in `errors`
// and printed ("SDRAM ERROR: ...").  Checked: the power-up sequence (PRECHARGE ALL, two AUTO REFRESH, MODE REGISTER
// SET with burst length 8, sequential, before any other command), tRCD, tRP, tRAS, tRFC, tWR, a READ/WRITE only to an
// activated bank and row, ACTIVATE only to a precharged bank, REFRESH only with all banks precharged, the refresh
// interval (REFRESH_NS between AUTO REFRESH commands, at most 9 intervals as the datasheets allow), and a data bus
// clash (the chip driving a beat while the controller writes).  Reads follow the programmed CAS latency (2 or 3), bursts
// of 8 words from a column aligned to 8.
module sdram_model #(
    parameter BA_BITS = 2,
    parameter ROW_BITS = 13,
    parameter COL_BITS = 9,
    parameter PERIOD_NS = 20.0,         // the controller's clock period
    parameter T_RCD_NS = 20.0,
    parameter T_RP_NS = 20.0,
    parameter T_RAS_NS = 42.0,
    parameter T_RFC_NS = 66.0,
    parameter T_WR_NS = 14.0,
    parameter REFRESH_NS = 7800.0,      // 64 ms / rows
    parameter MIN_INIT_REFS = 2,        // AUTO REFRESH commands required before the MODE REGISTER SET
    parameter CHECK_REFRESH = 1
) (
    input  wire                 clk,
    input  wire                 cke,
    input  wire                 cs_n,
    input  wire                 ras_n,
    input  wire                 cas_n,
    input  wire                 we_n,
    input  wire [BA_BITS-1:0]   ba,
    input  wire [ROW_BITS-1:0]  a,
    input  wire [1:0]           dqm,
    inout  wire [15:0]          dq
);
    localparam NB = 1 << BA_BITS;
    localparam WORDS = 1 << (BA_BITS + ROW_BITS + COL_BITS);

    reg [15:0] mem [0:WORDS-1];
    reg        row_open [0:NB-1];
    reg [ROW_BITS-1:0] row_of [0:NB-1];
    real       t_act [0:NB-1], t_pre [0:NB-1], t_wr_end [0:NB-1];
    real       t_ref, t_last_ref, t_cmd;
    integer    errors;
    integer    now;
    integer    reads, writes, refreshes;
    reg        mrs_done;
    integer    inits;                          // 0: nothing, 1: PRECHARGE ALL seen, 2/3: refreshes seen
    integer    cl;
    reg [15:0] out_v [0:15];                    // read pipeline: data and valid per clock ahead
    reg        out_en [0:15];
    reg [15:0] dq_o;
    reg        dq_oe;
    integer    wr_left;
    reg [BA_BITS-1:0] wr_ba;
    reg [ROW_BITS-1:0] wr_row;
    integer    wr_col;
    integer    i;
    integer    k;
    reg [BA_BITS+ROW_BITS+COL_BITS-1:0] addr;

    assign dq = dq_oe ? dq_o : 16'bz;

    initial begin
        errors = 0; now = 0; reads = 0; writes = 0; refreshes = 0; mrs_done = 0; inits = 0; cl = 0;
        t_ref = 0.0; t_last_ref = -1.0; wr_left = 0; dq_oe = 0; dq_o = 0; wr_col = 0; wr_ba = 0; wr_row = 0;
        for (i = 0; i < NB; i = i + 1) begin
            row_open[i] = 0; row_of[i] = 0; t_act[i] = -1e9; t_pre[i] = -1e9; t_wr_end[i] = -1e9;
        end
        for (i = 0; i < 16; i = i + 1) begin out_en[i] = 0; out_v[i] = 0; end
    end

    task err(input [8*48-1:0] msg);
        begin
            errors = errors + 1;
            $display("SDRAM ERROR at %0t: %0s", $time, msg);
        end
    endtask

    always @(posedge clk) begin
        now = now + 1;                                  // time in clock cycles (no delays: Verilator runs it too)
        t_cmd = now * PERIOD_NS;
        // read data leaving: entry 0 is for this clock
        dq_oe <= out_en[0];
        dq_o <= out_v[0];
        for (i = 0; i < 15; i = i + 1) begin out_en[i] = out_en[i+1]; out_v[i] = out_v[i+1]; end
        out_en[15] = 0;
        // write data arriving (beats after the one of the WRITE command)
        if (wr_left > 0) begin
            addr = {wr_ba, wr_row, wr_col[COL_BITS-1:0]};
            if (!dqm[0]) mem[addr][7:0] = dq[7:0];
            if (!dqm[1]) mem[addr][15:8] = dq[15:8];
            wr_col = wr_col + 1;
            wr_left = wr_left - 1;
            if (wr_left == 0) t_wr_end[wr_ba] = t_cmd;
        end
        // refresh interval
        if (CHECK_REFRESH != 0 && mrs_done && t_last_ref >= 0.0 && t_cmd - t_last_ref > 9.0 * REFRESH_NS) begin
            err("refresh interval exceeded");
            t_last_ref = t_cmd;
        end
        if (cke && !cs_n) begin
            case ({ras_n, cas_n, we_n})
                3'b111: ;                                                // NOP
                3'b000: begin                                            // MODE REGISTER SET
                    for (i = 0; i < NB; i = i + 1) if (row_open[i]) err("MRS with an open row");
                    if (inits < 1 + MIN_INIT_REFS) err("MRS before PRECHARGE ALL and the AUTO REFRESH commands");
                    if (a[2:0] != 3'b011 || a[3] != 1'b0) err("MRS: burst length must be 8, sequential");
                    if (a[6:4] != 3'd2 && a[6:4] != 3'd3) err("MRS: CAS latency must be 2 or 3");
                    cl = a[6:4];
                    mrs_done = 1;
                    t_last_ref = t_cmd;
                    t_ref = t_cmd;
                end
                3'b001: begin                                            // AUTO REFRESH
                    for (i = 0; i < NB; i = i + 1) if (row_open[i]) err("AUTO REFRESH with an open row");
                    if (t_cmd - t_ref < T_RFC_NS - 0.001 && inits > 1) err("tRFC violated");
                    for (i = 0; i < NB; i = i + 1) if (t_cmd - t_pre[i] < T_RP_NS - 0.001) err("tRP violated before REFRESH");
                    if (!mrs_done) begin
                        if (inits >= 1) inits = inits + 1; else err("AUTO REFRESH before PRECHARGE ALL");
                    end else begin
                        if (t_last_ref >= 0.0 && t_cmd - t_last_ref < 0.0) err("time went backwards");
                        refreshes = refreshes + 1;
                        t_last_ref = t_cmd;
                    end
                    t_ref = t_cmd;
                end
                3'b010: begin                                            // PRECHARGE
                    if (!mrs_done && inits == 0 && a[10]) begin inits = 1; t_ref = t_cmd; end
                    else if (!mrs_done) err("PRECHARGE during power-up outside the sequence");
                    for (i = 0; i < NB; i = i + 1) begin
                        if (a[10] || i == ba) begin
                            if (row_open[i]) begin
                                if (t_cmd - t_act[i] < T_RAS_NS - 0.001) err("tRAS violated");
                                if (t_cmd - t_wr_end[i] < T_WR_NS - 0.001) err("tWR violated");
                            end
                            row_open[i] = 0;
                            t_pre[i] = t_cmd;
                        end
                    end
                end
                3'b011: begin                                            // ACTIVATE
                    if (!mrs_done) err("ACTIVATE before the mode register is set");
                    if (row_open[ba]) err("ACTIVATE of an open bank");
                    if (t_cmd - t_pre[ba] < T_RP_NS - 0.001) err("tRP violated");
                    if (t_cmd - t_ref < T_RFC_NS - 0.001) err("tRFC violated before ACTIVATE");
                    row_open[ba] = 1;
                    row_of[ba] = a;
                    t_act[ba] = t_cmd;
                end
                3'b101, 3'b100: begin                                    // READ / WRITE
                    if (!mrs_done) err("READ/WRITE before the mode register is set");
                    else if (!row_open[ba]) err("READ/WRITE of a bank without an open row");
                    else if (t_cmd - t_act[ba] < T_RCD_NS - 0.001) err("tRCD violated");
                    if (a[2:0] != 3'b000) err("burst not aligned to 8");
                    if (a[10]) err("auto precharge not used by this controller");
                    if (!we_n) begin                                     // WRITE: first beat now
                        if (out_en[0] || out_en[1] || dq_oe) err("WRITE while read data is on the bus");
                        writes = writes + 1;
                        wr_ba = ba; wr_row = row_of[ba]; wr_col = a[COL_BITS-1:0];
                        addr = {wr_ba, wr_row, wr_col[COL_BITS-1:0]};
                        if (!dqm[0]) mem[addr][7:0] = dq[7:0];
                        if (!dqm[1]) mem[addr][15:8] = dq[15:8];
                        wr_col = wr_col + 1;
                        wr_left = 7;
                    end else begin
                        reads = reads + 1;
                        if (wr_left != 0) err("READ during a write burst");
                        for (k = 0; k < 8; k = k + 1) begin
                            out_en[cl + k - 1] = 1;
                            out_v[cl + k - 1] = mem[{ba, row_of[ba], a[COL_BITS-1:0] + k[COL_BITS-1:0]}];
                        end
                    end
                end
                default: err("unsupported command");
            endcase
        end
    end
endmodule
