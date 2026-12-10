module mac16_acc40 (
    input  wire               clk,
    input  wire               resetn,

    input  wire               load,
    input  wire signed [39:0]  initial_value,

    input  wire               enable,
    input  wire signed [15:0]  a,
    input  wire signed [15:0]  b,

    output reg  signed [39:0]  accumulator
);

    wire signed [31:0] product;
    wire signed [39:0] extended_product;

    assign product = a * b;

    // Preserve the sign when extending from 32 to 40 bits.
    assign extended_product = {
        {8{product[31]}}, product
    };

    always @(posedge clk) begin
        if (!resetn)
            accumulator <= 40'sd0;
        else if (load)
            accumulator <= initial_value;
        else if (enable)
            accumulator <= accumulator + extended_product;
    end

endmodule