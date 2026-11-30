// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Hussain Khan and contributors
// Weights in external SDRAM for a streamed-weight design (siliconize/ml/streamed.py): the memory side of the stream.
//
//   load  (load_en = 1): the bytes arriving on `load_*` (the weight image, first byte first, two bytes per 16-bit word, the
//         earlier one in the low byte) are written to the SDRAM from word address 0 on, in bursts of 8 words.  The image
//         is padded to whole bursts (16 bytes) by the host.  `load_idle` is high when no full burst is waiting or being written (a partial one is dropped when the load ends).
//   verify (automatic when load_en falls): the whole image (TOTAL bytes) is read back and its CRC-16 (CCITT-FALSE, as the
//         link's frames, over the bytes in order) is compared with EXPECT_CRC: `mem_ok` or `mem_bad` is set.  Until then the
//         design's input waits (`mem_busy`).
//   run   (load_en = 0): the design's input stream is `N0` elements from the host (`x_*`, then end markers pass through
//         untouched), then `WBYTES` weights read from the SDRAM, repeating for the next inference.  The SDRAM is read
//         ahead into a 16-word FIFO so the design is fed one weight per clock cycle; when the memory (a refresh, a row
//         change) is slower, the design's own valid/ready handshake makes it wait.  The pad bytes after the last weight
//         are read and dropped.
//
// Portable Verilog-2001.  `siliconize_sdram` (sdram_ctrl.v) drives the chip.
module siliconize_weight_mem #(
    parameter BA_BITS = 2,
    parameter ROW_BITS = 13,
    parameter COL_BITS = 9,
    parameter CL = 3,
    parameter INIT_CYCLES = 5000,
    parameter INIT_REFS = 2,
    parameter RP = 2,
    parameter RCD = 2,
    parameter RAS = 3,
    parameter RFC = 4,
    parameter WR = 2,
    parameter REFI = 390,
    parameter N0 = 4,                  // input elements per inference
    parameter WBYTES = 32,             // weights per inference
    parameter [15:0] EXPECT_CRC = 16'h0000   // CRC-16 of the padded image
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        load_en,
    input  wire        load_valid,
    output wire        load_ready,
    input  wire [7:0]  load_data,
    output wire        load_idle,
    output wire        mem_busy,       // verifying the image
    output reg         mem_ok,         // the image read back with the expected CRC
    output reg         mem_bad,        // ... with another CRC
    output wire        ready,          // the SDRAM is initialised
    // the design's input stream
    input  wire        x_valid,
    output wire        x_ready,
    input  wire [7:0]  x_data,
    input  wire        x_end,
    output wire        in_valid,
    input  wire        in_ready,
    output wire [7:0]  in_data,
    output wire        in_end,
    // the chip
    output wire        sdram_clk,
    output wire        sdram_cke,
    output wire        sdram_cs_n,
    output wire        sdram_ras_n,
    output wire        sdram_cas_n,
    output wire        sdram_we_n,
    output wire [BA_BITS-1:0]  sdram_ba,
    output wire [ROW_BITS-1:0] sdram_a,
    output wire [1:0]  sdram_dqm,
    inout  wire [15:0] sdram_dq
);
    localparam AW = BA_BITS + ROW_BITS + COL_BITS - 3;       // burst address bits
    localparam NB = (WBYTES + 15) / 16;                      // bursts per inference
    localparam TOTAL = NB * 16;                              // bytes per inference, with the pad
    localparam IW = 32;
    localparam [15:0] CRC_POLY = 16'h1021;
    localparam [15:0] CRC_INIT = 16'hFFFF;

    function [15:0] crc16;                                   // one more byte, MSB first (the link's CRC)
        input [15:0] crc;
        input [7:0] data;
        integer k;
        reg [15:0] c;
        begin
            c = crc ^ {data, 8'd0};
            for (k = 0; k < 8; k = k + 1) c = c[15] ? ({c[14:0], 1'b0} ^ CRC_POLY) : {c[14:0], 1'b0};
            crc16 = c;
        end
    endfunction

    // ---- the controller
    wire          c_valid, c_ready, c_we, c_take;
    wire [AW-1:0] c_addr;
    wire [15:0]   c_wdata, rd_data;
    wire          rd_valid;

    siliconize_sdram #(
        .BA_BITS(BA_BITS), .ROW_BITS(ROW_BITS), .COL_BITS(COL_BITS), .CL(CL), .INIT_CYCLES(INIT_CYCLES), .INIT_REFS(INIT_REFS),
        .RP(RP), .RCD(RCD), .RAS(RAS), .RFC(RFC), .WR(WR), .REFI(REFI)
    ) ctrl (
        .clk(clk), .rst(rst), .cmd_valid(c_valid), .cmd_ready(c_ready), .cmd_we(c_we), .cmd_addr(c_addr),
        .wr_take(c_take), .wr_data(c_wdata), .rd_valid(rd_valid), .rd_data(rd_data), .ready(ready),
        .sdram_clk(sdram_clk), .sdram_cke(sdram_cke), .sdram_cs_n(sdram_cs_n), .sdram_ras_n(sdram_ras_n),
        .sdram_cas_n(sdram_cas_n), .sdram_we_n(sdram_we_n), .sdram_ba(sdram_ba), .sdram_a(sdram_a),
        .sdram_dqm(sdram_dqm), .sdram_dq(sdram_dq)
    );

    // ---- loader: pair the bytes into words, collect 8 words, write them as one burst
    reg [15:0]    lbuf0, lbuf1, lbuf2, lbuf3, lbuf4, lbuf5, lbuf6, lbuf7;
    reg [3:0]     lcnt;                                      // words collected (8: write pending)
    reg [AW-1:0]  laddr;
    reg [2:0]     lbeat;
    reg [15:0]    lword;
    reg [7:0]     lo_byte;
    reg           half;                                      // the low byte of a word is held
    reg           c_take_q;                                  // the first beat was taken: the burst is under way
    wire          l_pending = lcnt == 4'd8;
    wire          l_cmd = load_en && l_pending && lbeat == 3'd0 && !c_take_q;
    assign load_ready = load_en && !l_pending;
    wire          l_word = load_valid && load_ready && half;
    assign load_idle = !l_pending && !c_take_q && !(l_word && lcnt == 4'd7);   // not while the last word of a burst arrives

    always @(*) begin
        case (lbeat)
            3'd0: lword = lbuf0;
            3'd1: lword = lbuf1;
            3'd2: lword = lbuf2;
            3'd3: lword = lbuf3;
            3'd4: lword = lbuf4;
            3'd5: lword = lbuf5;
            3'd6: lword = lbuf6;
            default: lword = lbuf7;
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            lcnt <= 4'd0; laddr <= {AW{1'b0}}; lbeat <= 3'd0; c_take_q <= 1'b0; half <= 1'b0; lo_byte <= 8'd0;
            lbuf0 <= 16'd0; lbuf1 <= 16'd0; lbuf2 <= 16'd0; lbuf3 <= 16'd0;
            lbuf4 <= 16'd0; lbuf5 <= 16'd0; lbuf6 <= 16'd0; lbuf7 <= 16'd0;
        end else if (!load_en) begin
            lcnt <= 4'd0; laddr <= {AW{1'b0}}; lbeat <= 3'd0; c_take_q <= 1'b0; half <= 1'b0;
        end else begin
            if (load_valid && load_ready) begin
                half <= !half;
                lo_byte <= load_data;
            end
            if (l_word) begin
                case (lcnt[2:0])
                    3'd0: lbuf0 <= {load_data, lo_byte};
                    3'd1: lbuf1 <= {load_data, lo_byte};
                    3'd2: lbuf2 <= {load_data, lo_byte};
                    3'd3: lbuf3 <= {load_data, lo_byte};
                    3'd4: lbuf4 <= {load_data, lo_byte};
                    3'd5: lbuf5 <= {load_data, lo_byte};
                    3'd6: lbuf6 <= {load_data, lo_byte};
                    default: lbuf7 <= {load_data, lo_byte};
                endcase
                lcnt <= lcnt + 4'd1;
            end
            if (c_take) begin
                c_take_q <= 1'b1;
                lbeat <= lbeat + 3'd1;
                if (lbeat == 3'd7) begin
                    lcnt <= 4'd0; laddr <= laddr + 1'b1; c_take_q <= 1'b0;
                end
            end
        end
    end

    // ---- reader: prefetch bursts into a FIFO of 16 words
    reg [15:0]    fifo [0:15];
    reg [3:0]     wp, rp;
    reg [4:0]     count;
    reg           bsel;                                      // which byte of the head word is next
    reg [AW-1:0]  raddr;
    reg [31:0]    rb;                                        // read bursts issued this inference
    reg           outstanding;
    reg [3:0]     got;
    wire          f_cmd = !load_en && ready && !outstanding && count <= 5'd8;
    wire          f_acc = f_cmd && c_ready;

    // ---- the design's input stream: N0 host elements, then TOTAL bytes from the FIFO (the last pad bytes dropped)
    reg           in_w;                                      // 0: inputs from the host, 1: weights from the memory
    reg           ver;                                       // the weight phase is the verification: nothing forwarded
    reg           load_en_q;
    reg [15:0]    crc;
    reg [IW-1:0]  icnt;
    wire          nonempty = count != 5'd0;
    wire          forward = !ver && icnt < WBYTES;
    wire [15:0]   head = fifo[rp];
    wire [7:0]    head_byte = bsel ? head[15:8] : head[7:0];
    assign in_valid = in_w ? (nonempty && forward) : x_valid;
    assign in_data = in_w ? head_byte : x_data;
    assign in_end = !in_w && x_end;
    assign x_ready = !in_w && in_ready;
    wire          pop_byte = in_w && nonempty && (forward ? in_ready : 1'b1);
    assign mem_busy = ver || load_en_q;                      // the read-back check is running (or about to)

    assign c_valid = load_en ? l_cmd : f_cmd;
    assign c_we = load_en;
    assign c_addr = load_en ? laddr : raddr;
    assign c_wdata = lword;

    always @(posedge clk) begin
        load_en_q <= load_en;
        if (rst) begin
            mem_ok <= 1'b0; mem_bad <= 1'b0; ver <= 1'b0; load_en_q <= 1'b0;
        end
        if (rst || load_en) begin
            wp <= 4'd0; rp <= 4'd0; count <= 5'd0; bsel <= 1'b0; raddr <= {AW{1'b0}}; rb <= 32'd0;
            outstanding <= 1'b0; got <= 4'd0; in_w <= 1'b0; icnt <= {IW{1'b0}}; crc <= CRC_INIT;
            if (load_en) begin mem_ok <= 1'b0; mem_bad <= 1'b0; ver <= 1'b0; end
        end else begin
            if (load_en_q) begin                                 // the load just ended: verify the image
                ver <= 1'b1; in_w <= 1'b1; icnt <= {IW{1'b0}}; crc <= CRC_INIT;
            end
            if (f_acc) begin
                outstanding <= 1'b1;
                got <= 4'd0;
                if (rb == NB - 1) begin rb <= 32'd0; raddr <= {AW{1'b0}}; end
                else begin rb <= rb + 32'd1; raddr <= raddr + 1'b1; end
            end
            if (rd_valid) begin
                fifo[wp] <= rd_data;
                wp <= wp + 4'd1;
                got <= got + 4'd1;
                if (got == 4'd7) outstanding <= 1'b0;
            end
            count <= count + {4'd0, rd_valid} - {4'd0, pop_byte && bsel};
            if (pop_byte) begin
                bsel <= !bsel;
                if (bsel) rp <= rp + 4'd1;
                if (ver) crc <= crc16(crc, head_byte);
            end
            // stream phases
            if (!in_w) begin
                if (x_valid && x_ready && !x_end) begin
                    if (icnt == N0 - 1) begin in_w <= 1'b1; icnt <= {IW{1'b0}}; end
                    else icnt <= icnt + 32'd1;
                end
            end else if (pop_byte) begin
                if (icnt == TOTAL - 1) begin
                    in_w <= 1'b0; icnt <= {IW{1'b0}};
                    if (ver) begin
                        ver <= 1'b0;
                        crc <= CRC_INIT;
                        mem_ok <= crc16(crc, head_byte) == EXPECT_CRC;
                        mem_bad <= crc16(crc, head_byte) != EXPECT_CRC;
                    end
                end else icnt <= icnt + 32'd1;
            end
        end
    end
endmodule
