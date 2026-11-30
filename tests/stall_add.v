// Test-only, hand-written stand-in for the compiled `add(a: UInt[8], b: UInt[8]) -> UInt[9]`.
// It obeys the siliconize top-level contract but, unlike the generated design, drops in_ready for long
// stretches (most of every 2^16 cycles, plus pseudo-random single-cycle gaps) and has a 3-cycle
// latency with several results in flight. Drivers that ignore in_ready or assume latency 1 fail.
// Output back-pressure: the whole pipeline stalls while a result waits for out_ready.
`default_nettype none
module add (
    input  wire       clk,
    input  wire       rst,
    input  wire       in_valid,
    output wire       in_ready,
    input  wire [7:0] a,
    input  wire [7:0] b,
    output reg        out_valid,
    input  wire       out_ready,
    output reg  [8:0] result
);
    reg [15:0] cnt;
    reg [7:0]  lfsr;
    reg [1:0]  v;
    reg [8:0]  s0, s1;
    wire       advance = !out_valid || out_ready;
    assign in_ready = (cnt[15:13] == 3'd0 || cnt[15:13] == 3'd5) && lfsr[0] && advance;
    always @(posedge clk) begin
        if (rst) begin
            cnt       <= 16'd0;
            lfsr      <= 8'h5a;
            v         <= 2'b00;
            out_valid <= 1'b0;
        end else begin
            cnt       <= cnt + 16'd1;
            lfsr      <= {lfsr[6:0], lfsr[7] ^ lfsr[5] ^ lfsr[4] ^ lfsr[3]};
            if (advance) begin
                v         <= {v[0], in_valid && in_ready};
                out_valid <= v[1];
            end
        end
        if (advance) begin
            s0     <= {1'b0, a} + {1'b0, b};
            s1     <= s0;
            result <= s1;
        end
    end
endmodule
`default_nettype wire
