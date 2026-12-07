
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#include "backward_prop.h"
#include "matrix.h"
#include "forward_prop.h"
#include "metrics.h"

#define MAX_LINE_SIZE 8192
// how many predictions/labels to show on each epoch line
#define MAX_PRINTED 10
#define NUM_PIXELS 784

#define BATCH_SIZE = 32

typedef struct {
    Matrix X;
    Matrix Y;
} Dataset;

int read_mnist();
void read_file(FILE* filename);
Matrix data_matrix();
Matrix matrix_test();
ForwardProp* gradient_descent(Dataset* train, Dataset* val, int iterations, double alpha);
void print_values(const char* label, const Matrix* values);
Dataset load_mnist_csv(const char* path, int offset, int count);
void test_prediction(ForwardProp* prop, Dataset* ds, int idx);




int main(void) {
    // int read = read_mnist();

    // //temporary matrix of 10 digits to predict 10 digits
    // Matrix m1 = matrix_test();

    // // clock() measures CPU time with sub-second resolution (time() only counts whole seconds)
    // clock_t start = clock();
    // Matrix m1_t = matrix_transpose(m1);
    // clock_t end = clock();

    // printf("time taken: %f seconds\n", (double)(end - start) / CLOCKS_PER_SEC);

    // free(m1.data);
    // free(m1_t.data);

    //Test with 10 digits to predict 10  digits - 100% accuracy
    // Matrix X = data_matrix();
    // Matrix y = create_matrix(1, 10);
    // for (int i = 0; i < 10; i++) {
    //     y.data[i] = i;
    // }

    // ForwardProp *prop = gradient_descent(X, y, 5000, 0.5);

    // free_forward_prop(prop);
    // free(prop);
    // free(X.data);
    // free(y.data);

    //get Mnist data - training and validation - test aside for final 

    //dataset have both X and Y
    Dataset train = load_mnist_csv("./archive/mnist_train.csv", 0, 50000);
    Dataset val = load_mnist_csv("./archive/mnist_train.csv", 50000, 10000);

    //MARK: MAIN GRADIENT DESCENT CALL
    ForwardProp *prop = gradient_descent(&train, &val, 100, 0.1);

    Dataset test = load_mnist_csv("./archive/mnist_test.csv", 0, 10000);
    // srand was already seeded in init_parameters
    do {
        test_prediction(prop, &test, rand() % test.X.cols);
        printf("Enter for another, q + Enter to quit: ");
    } while (getchar() != 'q');

    free(test.X.data);
    free(test.Y.data);
    free_forward_prop(prop);
    free(prop);
    free(train.X.data);
    free(train.Y.data);
    free(val.X.data);
    free(val.Y.data);
    return 0;
}

ForwardProp* gradient_descent(Dataset* train, Dataset* val, int iterations, double alpha) {
    // the struct needs real memory before init_parameters writes into it
    ForwardProp *forward_prop = malloc(sizeof(ForwardProp));
    if (forward_prop == NULL) {
        fprintf(stderr, "gradient_descent: allocation failed\n");
        exit(EXIT_FAILURE);
    }
    init_parameters(forward_prop, train->X.rows, 10);

    for (int i = 0; i < iterations; i++) {
        forward_prop = forward_propagation(forward_prop, train->X, 0, 0);
        BackwardProp backprop = backward_propagation(forward_prop, train->X, train->Y);

        forward_prop = update_params(forward_prop, &backprop, alpha);
        free_backward_prop(&backprop);

        // // a2 holds this epoch's softmax output from the forward pass
        // double loss = cross_entropy_loss(&forward_prop->a2, &Y);
        // double accuracy = get_accuracy(&forward_prop->a2, &Y);
        // Matrix preds = get_predictions(&forward_prop->a2);

        // printf("epoch %4d | loss: %.4f | accuracy: %.2f%%", i + 1, loss, accuracy * 100.0);
        // print_values(" | pred: ", &preds);
        // print_values(" | actual: ", &Y);
        // printf("\n");

        // free(preds.data);
        double tr_acc;
        double val_loss;
        double val_acc;
        if (i % 10 == 0) {
            tr_acc = get_accuracy(&forward_prop->a2, &train->Y);

            //forward-only pass on val (no bacprop, so no learning on it)
            forward_prop = forward_propagation(forward_prop, val->X, 0, 0);
            val_loss = cross_entropy_loss(&forward_prop->a2, &val->Y);
            val_acc  = get_accuracy(&forward_prop->a2, &val->Y);

        printf("epoch %4d | train acc %.2f%% | val loss %.4f | val acc %.2f%%\n",
                   i, tr_acc * 100, val_loss, val_acc * 100);}
        
    }

    return forward_prop;
}

// Runs one sample through the network, prints it as ASCII art with the guess and the real label
void test_prediction(ForwardProp* prop, Dataset* ds, int idx) {
    // pull column idx out as a 784 x 1 matrix
    Matrix x = create_matrix(NUM_PIXELS, 1);
    for (int p = 0; p < NUM_PIXELS; p++) {
        x.data[p] = ds->X.data[p * ds->X.cols + idx];
    }

    prop = forward_propagation(prop, x, 0, 0);
    Matrix pred = get_predictions(&prop->a2);
    int guess = (int)pred.data[0];

    const char* shades = " .:-=+*#%@";
    for (int r = 0; r < 28; r++) {
        for (int c = 0; c < 28; c++) {
            char ch = shades[(int)(x.data[r * 28 + c] * 9)];
            putchar(ch); putchar(ch);  // doubled so the digit isn't squashed sideways
        }
        putchar('\n');
    }
    printf("sample %d | guess: %d (%.1f%%) | actual: %d %s\n",
           idx, guess, prop->a2.data[guess] * 100, (int)ds->Y.data[idx],
           guess == (int)ds->Y.data[idx] ? "✓" : "✗");

    free(pred.data);
    free(x.data);
}

// Prints up to the first MAX_PRINTED values of a 1 x m (or m x 1) matrix as [a b c ...]
void print_values(const char* label, const Matrix* values) {
    int m = values->rows * values->cols;
    int shown = m < MAX_PRINTED ? m : MAX_PRINTED;

    printf("%s[", label);
    for (int j = 0; j < shown; j++) {
        printf(j == 0 ? "%d" : " %d", (int)values->data[j]);
    }
    printf(m > shown ? " ...]" : "]");
}

//make a 1d matrix with 10 digits 0 to 9
Matrix data_matrix() {
    Matrix mat = create_matrix(1, 10);
    for (int i = 0; i < 10; i++) {
        set_matrix_value(&mat, 0, i, i/9.0);
    }

    return mat;
}

Matrix matrix_test() {
    // 100000x100000 would be 80 GB and overflows the int index in set_matrix_value.
    // 5000x5000 doubles = 200 MB.
    Matrix mat = create_matrix(5000, 5000);
    for (int i = 0; i < mat.rows; i++) {
        for (int j = 0; j < mat.cols; j++) {
            set_matrix_value(&mat, i, j, i*j);
        }
    }
    return mat;
}

//reading from the MNIST dataset 
int read_mnist() {

    const char* train_file = "./archive/mnist_train.csv";
    const char* test_file = "./archive/mnist_test.csv";

    int is_ok = EXIT_FAILURE;


    FILE* train_fp = fopen(train_file, "r");
    FILE* test_fp = fopen(test_file, "r");

    if (!train_fp) {
        perror("Failed to open file");
        return is_ok;
    }

    if (!test_fp) {
        perror("Failed to open file");
        return is_ok;
    }


    printf("READING TRAINING FILE");
    read_file(train_fp);

    //read testing file 
    printf("READING TESTING FILE");
    read_file(test_fp);
   
    fclose(train_fp);
    fclose(test_fp);

    return EXIT_SUCCESS;
}

void read_file(FILE* filename) {
char buffer[MAX_LINE_SIZE];
int row = 0;

    // read testing file
    while (fgets(buffer, MAX_LINE_SIZE, filename) != NULL) {
        row++;

        if (row == 1 ) {
            continue;
        }

        printf("\r\033[KReading row %d:\n", row);

        //tokenize line with ',' as a delimiter
        char *token = strtok(buffer, ",");
        int column = 0;

        while (token != 0) {
            token[strcspn(token, "\r\n")] = 0;

            printf("  \r\033[KColumn %d: %s\n", column, token);

            //move to the next token 
            token = strtok(NULL, ",");
            column++;

        }
        printf("\n");

    } 
}


Dataset load_mnist_csv(const char* path, int offset, int count) {
    FILE* fp = fopen(path, "r");
    if (!fp) { perror(path); exit(EXIT_FAILURE);}

    char buffer[MAX_LINE_SIZE];
    fgets(buffer, sizeof buffer, fp);
    for (int i = 0; i < offset; i++) {
        fgets(buffer, sizeof buffer, fp);
    }

    Dataset ds = { create_matrix(NUM_PIXELS, count), create_matrix(1, count)};

    for (int s = 0; s < count; s++) {
        if (!fgets(buffer, sizeof buffer, fp)) {
            fprintf(stderr, "%s: only %d of %d rows\n", path, s, count);
            exit(EXIT_FAILURE);
        }

        char* token = strtok(buffer, ",");
        ds.Y.data[s] = atoi(token);
        for (int p = 0; p < NUM_PIXELS; p++) {
            token = strtok(NULL, ",");
            if (!token) {
                fprintf(stderr, "row %d is short\n", s);
                exit(EXIT_FAILURE);
            }
            //normalise value
            ds.X.data[p * count + s] = atof(token) / 255.0;
        }
    }

    fclose(fp);
    return ds;
}

