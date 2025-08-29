#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define INPUT_NODES 2
#define HIDDEN_NODES 2
#define OUTPUT_NODES 1
#define LEARNING_RATE 0.5

// Sigmoid activation function
double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

// Derivative of sigmoid
double sigmoid_derivative(double x)
{
    return x * (1.0 - x);
}

// Initialize weights randomly
void init_weights(double weights[], int size)
{
    for (int i = 0; i < size; i++)
    {
        weights[i] = ((double)rand() / RAND_MAX) * 2 - 1; // random [-1,1]
    }
}

int main()
{
    srand(time(0));

    // Training data (XOR problem)
    double inputs[4][INPUT_NODES] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    double targets[4][OUTPUT_NODES] = {{0}, {1}, {1}, {0}};

    // Weights
    double w_input_hidden[INPUT_NODES][HIDDEN_NODES];
    double w_hidden_output[HIDDEN_NODES][OUTPUT_NODES];

    // Initialize weights
    init_weights(&w_input_hidden[0][0], INPUT_NODES * HIDDEN_NODES);
    init_weights(&w_hidden_output[0][0], HIDDEN_NODES * OUTPUT_NODES);

    // Training loop
    for (int epoch = 0; epoch < 10000; epoch++)
    {
        for (int sample = 0; sample < 4; sample++)
        {
            // Forward pass
            double hidden[HIDDEN_NODES];
            double output[OUTPUT_NODES];

            for (int j = 0; j < HIDDEN_NODES; j++)
            {
                hidden[j] = 0;
                for (int i = 0; i < INPUT_NODES; i++)
                {
                    hidden[j] += inputs[sample][i] * w_input_hidden[i][j];
                }
                hidden[j] = sigmoid(hidden[j]);
            }

            for (int k = 0; k < OUTPUT_NODES; k++)
            {
                output[k] = 0;
                for (int j = 0; j < HIDDEN_NODES; j++)
                {
                    output[k] += hidden[j] * w_hidden_output[j][k];
                }
                output[k] = sigmoid(output[k]);
            }

            // Compute output error
            double output_error[OUTPUT_NODES];
            for (int k = 0; k < OUTPUT_NODES; k++)
            {
                output_error[k] = targets[sample][k] - output[k];
            }

            // Backpropagation - output to hidden
            double delta_output[OUTPUT_NODES];
            for (int k = 0; k < OUTPUT_NODES; k++)
            {
                delta_output[k] = output_error[k] * sigmoid_derivative(output[k]);
            }

            double delta_hidden[HIDDEN_NODES];
            for (int j = 0; j < HIDDEN_NODES; j++)
            {
                delta_hidden[j] = 0;
                for (int k = 0; k < OUTPUT_NODES; k++)
                {
                    delta_hidden[j] += delta_output[k] * w_hidden_output[j][k];
                }
                delta_hidden[j] *= sigmoid_derivative(hidden[j]);
            }

            // Update weights hidden -> output
            for (int j = 0; j < HIDDEN_NODES; j++)
            {
                for (int k = 0; k < OUTPUT_NODES; k++)
                {
                    w_hidden_output[j][k] += LEARNING_RATE * delta_output[k] * hidden[j];
                }
            }

            // Update weights input -> hidden
            for (int i = 0; i < INPUT_NODES; i++)
            {
                for (int j = 0; j < HIDDEN_NODES; j++)
                {
                    w_input_hidden[i][j] += LEARNING_RATE * delta_hidden[j] * inputs[sample][i];
                }
            }
        }
    }

    // Print final output
    printf("Trained outputs:\n");
    for (int sample = 0; sample < 4; sample++)
    {
        double hidden[HIDDEN_NODES];
        double output[OUTPUT_NODES];

        for (int j = 0; j < HIDDEN_NODES; j++)
        {
            hidden[j] = 0;
            for (int i = 0; i < INPUT_NODES; i++)
            {
                hidden[j] += inputs[sample][i] * w_input_hidden[i][j];
            }
            hidden[j] = sigmoid(hidden[j]);
        }

        for (int k = 0; k < OUTPUT_NODES; k++)
        {
            output[k] = 0;
            for (int j = 0; j < HIDDEN_NODES; j++)
            {
                output[k] += hidden[j] * w_hidden_output[j][k];
            }
            output[k] = sigmoid(output[k]);
            printf("%f ", output[k]);
        }
        printf("\n");
    }

    return 0;
}
