module conv_layer #(
    parameter IN_SIZE = 28,
    parameter IN_CHANNELS = 1,
    parameter OUT_CHANNELS = 3,
    parameter WEIGHT_FILE = "exports/conv1_weight.mem",
    parameter BIAS_FILE = "exports/conv1_bias.mem"
) (
    input  wire               clk,
    input  wire               resetn,
    input  wire               start,

    input  wire               input_we,
    input  wire [15:0]        input_addr,
    input  wire signed [15:0] input_data,

    output reg                busy,
    output reg                done,

    output reg                output_valid,
    output reg  [15:0]        output_addr,
    output reg signed [15:0]  output_data
);

    localparam OUT_SIZE = IN_SIZE - 4;
    localparam INPUT_COUNT = IN_CHANNELS * IN_SIZE * IN_SIZE;
    localparam WEIGHT_COUNT = OUT_CHANNELS * IN_CHANNELS * 25;

    localparam IDLE      = 3'd0;
    localparam BIAS_WAIT = 3'd1;
    localparam LOAD_BIAS = 3'd2;
    localparam READ_TAP  = 3'd3;
    localparam MAC_TAP   = 3'd4;
    localparam EMIT      = 3'd5;
    localparam FINISH    = 3'd6;

    reg [2:0] state;

    // Counters cover the dimensions of both planned CNN layers.
    reg [7:0] oc, ic;
    reg [7:0] oy, ox;
    reg [7:0] ky, kx;

    (* ramstyle = "M9K" *)
    reg signed [15:0] input_memory [0:INPUT_COUNT-1];

    (* ramstyle = "M9K" *)
    reg signed [15:0] weight_memory [0:WEIGHT_COUNT-1];

    reg signed [31:0] bias_memory [0:OUT_CHANNELS-1];

    reg signed [15:0] input_q;
    reg signed [15:0] weight_q;
    reg signed [31:0] bias_q;

    wire [15:0] read_address;
    wire [15:0] weight_address;

    assign read_address =
        ic * IN_SIZE * IN_SIZE
        + (oy + ky) * IN_SIZE
        + ox + kx;

    assign weight_address =
        (oc * IN_CHANNELS + ic) * 25
        + ky * 5 + kx;

    initial begin
        $readmemh(WEIGHT_FILE, weight_memory);
        $readmemh(BIAS_FILE, bias_memory);
    end

    // Synchronous memory reads, with no reset on RAM outputs.
    always @(posedge clk) begin
        input_q  <= input_memory[read_address];
        weight_q <= weight_memory[weight_address];
        bias_q   <= bias_memory[oc];

        if (resetn && input_we && !busy
            && input_addr < INPUT_COUNT)
            input_memory[input_addr] <= input_data;
    end

    wire signed [39:0] accumulator;
    wire signed [39:0] extended_bias;

    assign extended_bias = {{8{bias_q[31]}}, bias_q};

    mac16_acc40 mac (
        .clk           (clk),
        .resetn        (resetn),
        .load          (state == LOAD_BIAS),
        .initial_value (extended_bias),
        .enable        (state == MAC_TAP),
        .a             (input_q),
        .b             (weight_q),
        .accumulator   (accumulator)
    );

    function signed [15:0] requantize;
        input signed [39:0] value;
        reg signed [39:0] shifted;
        begin
            shifted = value >>> 8;

            if (shifted > 40'sd32767)
                requantize = 16'sh7fff;
            else if (shifted < -40'sd32768)
                requantize = 16'sh8000;
            else
                requantize = shifted[15:0];
        end
    endfunction

    always @(posedge clk) begin
        if (!resetn) begin
            state <= IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            output_valid <= 1'b0;
            output_addr <= 16'd0;
            output_data <= 16'sd0;

            oc <= 0;
            ic <= 0;
            oy <= 0;
            ox <= 0;
            ky <= 0;
            kx <= 0;
        end else begin
            done <= 1'b0;
            output_valid <= 1'b0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy <= 1'b1;
                        oc <= 0;
                        ic <= 0;
                        oy <= 0;
                        ox <= 0;
                        ky <= 0;
                        kx <= 0;
                        state <= BIAS_WAIT;
                    end
                end

                // Allow the bias memory read to settle.
                BIAS_WAIT:
                    state <= LOAD_BIAS;

                LOAD_BIAS:
                    state <= READ_TAP;

                // Allow synchronous operand reads to complete.
                READ_TAP:
                    state <= MAC_TAP;

                MAC_TAP: begin
                    if (kx == 4 && ky == 4
                        && ic == IN_CHANNELS - 1) begin
                        state <= EMIT;
                    end else begin
                        if (kx == 4) begin
                            kx <= 0;

                            if (ky == 4) begin
                                ky <= 0;
                                ic <= ic + 1'b1;
                            end else begin
                                ky <= ky + 1'b1;
                            end
                        end else begin
                            kx <= kx + 1'b1;
                        end

                        state <= READ_TAP;
                    end
                end

                EMIT: begin
                    // The final product was accumulated on
                    // the previous clock.
                    output_data <= requantize(accumulator);
                    output_addr <=
                        oc * OUT_SIZE * OUT_SIZE
                        + oy * OUT_SIZE + ox;
                    output_valid <= 1'b1;

                    ic <= 0;
                    ky <= 0;
                    kx <= 0;

                    if (ox == OUT_SIZE - 1) begin
                        ox <= 0;

                        if (oy == OUT_SIZE - 1) begin
                            oy <= 0;

                            if (oc == OUT_CHANNELS - 1) begin
                                state <= FINISH;
                            end else begin
                                oc <= oc + 1'b1;
                                state <= BIAS_WAIT;
                            end
                        end else begin
                            oy <= oy + 1'b1;
                            state <= BIAS_WAIT;
                        end
                    end else begin
                        ox <= ox + 1'b1;
                        state <= BIAS_WAIT;
                    end
                end

                FINISH: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    state <= IDLE;
                end

                default: begin
                    state <= IDLE;
                    busy <= 1'b0;
                end
            endcase
        end
    end

endmodule