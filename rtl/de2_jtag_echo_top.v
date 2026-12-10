module de2_jtag_echo_top (
    input  wire       CLOCK_50,
    output wire [3:0] LEDR,
    output wire [1:0] LEDG
);

    reg [15:0] reset_pipe = 16'b0;

    always @(posedge CLOCK_50)
        reset_pipe <= {reset_pipe[14:0], 1'b1};

    wire resetn = &reset_pipe;

    localparam READ_DATA    = 3'd0;
    localparam CHECK_DATA   = 3'd1;
    localparam READ_CONTROL = 3'd2;
    localparam CHECK_SPACE  = 3'd3;
    localparam WRITE_DATA   = 3'd4;

    reg [2:0] state;
    reg [31:0] read_value;
    reg [7:0] echo_byte;

    reg received;
    reg transmitted;

    wire uart_chipselect;
    wire uart_address;
    wire uart_read_n;
    wire uart_write_n;
    wire [31:0] uart_readdata;
    wire [31:0] uart_writedata;
    wire uart_waitrequest;

    wire reading =
        (state == READ_DATA) || (state == READ_CONTROL);

    wire writing = (state == WRITE_DATA);

    assign uart_chipselect = resetn && (reading || writing);
    assign uart_address = (state == READ_CONTROL);
    assign uart_read_n = !(resetn && reading);
    assign uart_write_n = !(resetn && writing);
    assign uart_writedata = {24'b0, echo_byte};

    assign LEDR = echo_byte[3:0];
    assign LEDG[0] = received;
    assign LEDG[1] = transmitted;

    jtag_link uart (
        .clk_clk          (CLOCK_50),
        .reset_reset_n    (resetn),

        .uart_chipselect  (uart_chipselect),
        .uart_address     (uart_address),
        .uart_read_n      (uart_read_n),
        .uart_readdata    (uart_readdata),
        .uart_write_n     (uart_write_n),
        .uart_writedata   (uart_writedata),
        .uart_waitrequest (uart_waitrequest)
    );

    always @(posedge CLOCK_50) begin
        if (!resetn) begin
            state <= READ_DATA;
            read_value <= 0;
            echo_byte <= 0;
            received <= 0;
            transmitted <= 0;
        end else begin
            case (state)
                READ_DATA: begin
                    if (!uart_waitrequest) begin
                        read_value <= uart_readdata;
                        state <= CHECK_DATA;
                    end
                end

                CHECK_DATA: begin
                    // RVALID is bit 15.
                    if (read_value[15]) begin
                        echo_byte <= read_value[7:0];
                        received <= 1;
                        state <= READ_CONTROL;
                    end else begin
                        state <= READ_DATA;
                    end
                end

                READ_CONTROL: begin
                    if (!uart_waitrequest) begin
                        read_value <= uart_readdata;
                        state <= CHECK_SPACE;
                    end
                end

                CHECK_SPACE: begin
                    // WSPACE is bits 31:16.
                    if (read_value[31:16] != 0)
                        state <= WRITE_DATA;
                    else
                        state <= READ_CONTROL;
                end

                WRITE_DATA: begin
                    if (!uart_waitrequest) begin
                        transmitted <= 1;
                        state <= READ_DATA;
                    end
                end

                default:
                    state <= READ_DATA;
            endcase
        end
    end

endmodule