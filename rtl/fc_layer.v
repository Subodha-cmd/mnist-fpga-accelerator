module fc_layer (
    input  wire               clk,
    input  wire               resetn,
    input  wire               start,

    input  wire               input_we,
    input  wire [15:0]        input_addr,
    input  wire signed [15:0] input_data,

    output reg                busy,
    output reg                done,

    output reg                score_valid,
    output reg [3:0]          score_addr,
    output reg signed [39:0]  score_data,

    output reg [3:0]          prediction
);

    localparam IDLE      = 3'd0;
    localparam BIAS_WAIT = 3'd1;
    localparam LOAD_BIAS = 3'd2;
    localparam READ_TAP  = 3'd3;
    localparam MAC_TAP   = 3'd4;
    localparam EMIT      = 3'd5;
    localparam FINISH    = 3'd6;

    reg [2:0] state;
    reg [3:0] class_index;
    reg [5:0] feature_index;

    reg signed [15:0] input_memory [0:47];

    (* ramstyle = "M9K" *)
    reg signed [15:0] weight_memory [0:479];

    reg signed [31:0] bias_memory [0:9];

    reg signed [15:0] input_q;
    reg signed [15:0] weight_q;
    reg signed [31:0] bias_q;

    reg signed [39:0] best_score;

    wire [8:0] weight_address;
    assign weight_address = class_index * 48 + feature_index;

    initial begin
        $readmemh("exports/fc_weight.mem", weight_memory);
        $readmemh("exports/fc_bias.mem", bias_memory);
    end

    // Synchronous operand reads.
    always @(posedge clk) begin
        input_q <= input_memory[feature_index];
        weight_q <= weight_memory[weight_address];
        bias_q <= bias_memory[class_index];

        if (resetn && input_we && !busy && input_addr < 48)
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

    always @(posedge clk) begin
        if (!resetn) begin
            state <= IDLE;
            busy <= 0;
            done <= 0;

            score_valid <= 0;
            score_addr <= 0;
            score_data <= 0;
            prediction <= 0;

            class_index <= 0;
            feature_index <= 0;
            best_score <= 0;
        end else begin
            done <= 0;
            score_valid <= 0;

            case (state)
                IDLE: begin
                    if (start) begin
                        busy <= 1;
                        class_index <= 0;
                        feature_index <= 0;
                        prediction <= 0;
                        best_score <= 0;
                        state <= BIAS_WAIT;
                    end
                end

                BIAS_WAIT:
                    state <= LOAD_BIAS;

                LOAD_BIAS:
                    state <= READ_TAP;

                READ_TAP:
                    state <= MAC_TAP;

                MAC_TAP: begin
                    if (feature_index == 47) begin
                        state <= EMIT;
                    end else begin
                        feature_index <= feature_index + 1'b1;
                        state <= READ_TAP;
                    end
                end

                EMIT: begin
                    // Keep the full score: no shift or saturation.
                    score_valid <= 1;
                    score_addr <= class_index;
                    score_data <= accumulator;

                    // Always accept class zero first.
                    // Strict comparison preserves the first index on ties.
                    if (class_index == 0
                        || accumulator > best_score) begin
                        best_score <= accumulator;
                        prediction <= class_index;
                    end

                    if (class_index == 9) begin
                        state <= FINISH;
                    end else begin
                        class_index <= class_index + 1'b1;
                        feature_index <= 0;
                        state <= BIAS_WAIT;
                    end
                end

                FINISH: begin
                    busy <= 0;
                    done <= 1;
                    state <= IDLE;
                end

                default: begin
                    busy <= 0;
                    state <= IDLE;
                end
            endcase
        end
    end

endmodule