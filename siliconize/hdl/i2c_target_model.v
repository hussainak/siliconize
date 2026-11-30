// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Hussain Khan and contributors
// Behavioural I2C target (slave) for simulation: a 24C02-style register file, portable Verilog-2001, event driven
// (Icarus and Verilator --timing).  Not synthesizable and not part of the compiler's output: it stands in for a real
// part (EEPROM / sensor) on the bus of a design under test.
//
// The bus is two wired-AND lines; the target never drives a line high, it only pulls low:
//     wire scl = ~(master_scl_low | t_scl_low);   wire sda = ~(master_sda_low | t_sda_low);
//
// Transactions (like a 24C02 or a sensor with a register pointer):
//     write:  START, ADDR+W, pointer, data, data ... STOP    (data goes to mem[pointer], the pointer then increments)
//     read:   START, ADDR+W, pointer, repeated START, ADDR+R, data ... (master ACKs every byte but the last), STOP
//     read at the current pointer: START, ADDR+R, data ... STOP
// A byte the target does not accept is NACKed: another address, `reject` (busy, like a 24C02 in its write cycle) for
// the address byte, `wp` (write protect) for data bytes (the pointer byte is still acknowledged).
// A read the master ends with NACK releases the bus; the target then ignores everything until the next START.
// Clock stretching: after every falling SCL edge the target holds SCL low for STRETCH_NS (0 = never).
`timescale 1ns/1ps
module i2c_target_model #(
    parameter [6:0] ADDR = 7'h50,
    parameter integer STRETCH_NS = 0
) (
    input  wire scl,
    input  wire sda,
    output reg  scl_low,
    output reg  sda_low,
    input  wire reject,
    input  wire wp
);
    reg [7:0] mem [0:255];            // the register file: read and write it from the testbench as dut.mem[i]
    reg [7:0] ptr;
    reg [7:0] shift, rbyte;
    integer   bitn;                   // SCL rising edges since START
    integer   phase;                  // 0 idle (ignore the bus), 1 address byte, 2 pointer byte, 3 data in, 4 data out
    reg       rw, mnack;
    integer   n_start, n_stop, n_ack, n_nack, n_wr, n_rd;   // event counters for the testbench
    integer   i;

    initial begin
        scl_low = 1'b0; sda_low = 1'b0; ptr = 8'h00; shift = 8'h00; rbyte = 8'h00;
        bitn = 0; phase = 0; rw = 1'b0; mnack = 1'b0;
        n_start = 0; n_stop = 0; n_ack = 0; n_nack = 0; n_wr = 0; n_rd = 0;
        for (i = 0; i < 256; i = i + 1) mem[i] = (i * 5 + 17) & 8'hFF;
    end

    // START / repeated START: SDA falls while SCL is high.  STOP: SDA rises while SCL is high.  (No STOP before the first START: the lines
    // settle at time 0, and Verilator has no x.)
    reg sda_q = 1'bx;
    always @(sda) begin
        if (scl === 1'b1 && sda === 1'b0 && sda_q === 1'b1) begin
            phase = 1; bitn = 0; sda_low = 1'b0; n_start = n_start + 1;
        end else if (scl === 1'b1 && sda === 1'b1 && sda_q === 1'b0 && n_start != 0) begin
            phase = 0; sda_low = 1'b0; n_stop = n_stop + 1;
        end
        sda_q = sda;
    end

    // SCL rising edge: the master's data bit is valid (or, when reading, the master's ACK / NACK)
    always @(posedge scl) if (phase != 0) begin
        if (phase == 4 && bitn == 8) mnack = sda;
        else if (bitn < 8) shift = {shift[6:0], sda};
        bitn = bitn + 1;
    end

    // SCL falling edge: act on the bit that just ended, and set what SDA does for the next one.  A stretching target
    // holds SCL low meanwhile and releases it after setting SDA (a delay in this block lets the SCL edge that follows
    // run in the middle of it, so the state is updated before the delay).
    reg sda_next;
    always @(negedge scl) if (phase != 0) begin
        if (STRETCH_NS > 0) scl_low = 1'b1;
        sda_next = sda_low;
        if (bitn < 8) begin
            if (phase == 4) sda_next = ~rbyte[7 - bitn];                 // next bit of the byte being read
        end else if (bitn == 8) begin                                   // the eight bits are in: acknowledge?
            case (phase)
                1: begin
                    rw = shift[0];
                    if (shift[7:1] == ADDR && !reject) begin sda_next = 1'b1; n_ack = n_ack + 1; end
                    else begin phase = 0; n_nack = n_nack + 1; end
                end
                2: begin ptr = shift; sda_next = 1'b1; end
                3: if (wp) n_nack = n_nack + 1;
                   else begin mem[ptr] = shift; ptr = ptr + 8'd1; sda_next = 1'b1; n_wr = n_wr + 1; end
                default: sda_next = 1'b0;                               // reading: the master answers
            endcase
        end else begin                                                  // the ACK slot is over
            sda_next = 1'b0; bitn = 0;
            case (phase)
                1: if (rw) begin phase = 4; rbyte = mem[ptr]; sda_next = ~rbyte[7]; end else phase = 2;
                2: phase = 3;
                4: begin
                    n_rd = n_rd + 1;
                    if (mnack) phase = 0;
                    else begin ptr = ptr + 8'd1; rbyte = mem[ptr]; sda_next = ~rbyte[7]; end
                end
                default: ;
            endcase
        end
        if (STRETCH_NS > 0) begin
            #(STRETCH_NS);
            sda_low = sda_next;
            #1;                                                         // (SDA is stable before SCL rises: no false START)
            scl_low = 1'b0;
        end else sda_low = sda_next;
    end
endmodule
