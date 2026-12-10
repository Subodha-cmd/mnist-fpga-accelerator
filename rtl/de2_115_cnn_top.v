module de2_115_cnn_top (
    input  wire       CLOCK_50,
    output wire [3:0] LEDR,
    output wire [1:0] LEDG
);

    // Automatic startup reset.
    reg [15:0] reset_pipe = 16'b0;

    always @(posedge CLOCK_50)
        reset_pipe <= {reset_pipe[14:0], 1'b1};

    wire resetn = &reset_pipe;

    localparam LOAD_WAIT  = 3'd0;
    localparam LOAD_WRITE = 3'd1;
    localparam LAUNCH     = 3'd2;
    localparam WAIT_DONE  = 3'd3;
    localparam HOLD       = 3'd4;

    reg [2:0] state;
    reg [9:0] load_index;

    reg [7:0] image_rom [0:783];
    reg [7:0] image_q;

    initial begin
        $readmemh("vectors/digit_7/pixels.mem", image_rom);
    end

    // Synchronous image ROM read.
    always @(posedge CLOCK_50)
        image_q <= image_rom[load_index];

    wire core_busy;
    wire core_done;
    wire [31:0] core_cycles;
    wire [3:0] core_prediction;

    reg [3:0] result;
    reg complete;
    reg prediction_matches;

    assign LEDR = result;
    assign LEDG[0] = complete;
    assign LEDG[1] = prediction_matches;

    cnn_core core (
        .clk(CLOCK_50),
        .resetn(resetn),
        .start(state == LAUNCH),

        .pixel_we(resetn && state == LOAD_WRITE),
        .pixel_addr({6'b0, load_index}),
        .pixel_data(image_q),

        .busy(core_busy),
        .done(core_done),
        .cycles(core_cycles),
        .prediction(core_prediction),

        .score_valid(),
        .score_addr(),
        .score_data()
    );

    always @(posedge CLOCK_50) begin
        if (!resetn) begin
            state <= LOAD_WAIT;
            load_index <= 0;
            result <= 0;
            complete <= 0;
            prediction_matches <= 0;
        end else begin
            case (state)
                LOAD_WAIT:
                    state <= LOAD_WRITE;

                LOAD_WRITE: begin
                    if (load_index == 783) begin
                        state <= LAUNCH;
                    end else begin
                        load_index <= load_index + 1'b1;
                        state <= LOAD_WAIT;
                    end
                end

                LAUNCH:
                    state <= WAIT_DONE;

                WAIT_DONE: begin
                    if (core_done) begin
                        result <= core_prediction;
                        complete <= 1;
                        prediction_matches <=
                            (core_prediction == 4'd7);
                        state <= HOLD;
                    end
                end

                HOLD:
                    state <= HOLD;

                default:
                    state <= LOAD_WAIT;
            endcase
        end
    end

endmodule