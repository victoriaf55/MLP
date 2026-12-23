import java.util.*;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.io.FileWriter;


/*
 * Multi-Layer Perceptron with one hidden layer
 * Use tanh hidden units and sigmoidal output units
 * authors: Victoria Feng
 */

public class MLP {
    // Attributes
    private int NI;     // number of inputs
    private int NH;     // number of hidden units
    private int NO;     // number of outputs

    private double WH[][];  // array containing the weights for the hidden layer (size NH x NI)
    private double WO[][];  // array containing the weights for the output layer (size NO x NH)
    private double BH[];  // array containing the biases for the hidden layer (size NH x 1)
    private double BO[];  // array containing the biases for the output layer (size NO x 1)

    private double dWH[][];     // array containing the weight changes for the hidden layer (size NH x NI)
    private double dWO[][];     // array containing the weight changes for the output layer (size NO x NH)
    private double dBH[];   // array containing the bias changes for the hidden layer (size NH x 1)
    private double dBO[];   // array containing the bias changes for the output layer (size NO x 1)

    private double ZH[];    // array containing the activations for the hidden layer (size NH x 1)
    private double ZO[];    // array containing the activations for the output layer (size NO x 1)
    private double H[];     // array containing the outputs of the hidden units (size NH x 1)
    private double O[];     // array containing the outputs (size NO x 1)

    private Random rand;


    public MLP(int NI, int NH, int NO, int seed) {
        this.NI = NI; 
        this.NH = NH; 
        this.NO = NO;

        WH = new double[NH][NI];
        WO = new double[NO][NH];
        BH = new double[NH];
        BO = new double[NO];

        dWH = new double[NH][NI];
        dWO = new double[NO][NH];
        dBH = new double[NH];
        dBO = new double[NO];

        ZH = new double[NH];
        ZO = new double[NO];
        H = new double[NH];
        O = new double[NO];

        rand = new Random(seed);

        initWeights();
    }


    // Initialize weights using Xavier initialization, biases and weight changes to 0
    private void initWeights() {
        // For hidden layer
        for (int i = 0; i < NH; i++) {
            BH[i] = 0;  // Initialize biases to 0
            dBH[i] = 0;     // Initialize bias changes to 0

            for (int j = 0; j < NI; j++) {
                WH[i][j] = (rand.nextDouble()*2 - 1) / Math.sqrt(NI);  // Initialize weights to random values within [-(1/sqrt(NI)), 1/sqrt(NI)]
                dWH[i][j] = 0;  // Initialize weight changes to 0
            }
        }

        // For output layer
        for (int i = 0; i < NO; i++) {
            BO[i] = 0;  // Initialize biases to 0
            dBO[i] = 0;     // Initialize bias changes to 0

            for (int j = 0; j < NH; j++) {
                WO[i][j] = (rand.nextDouble()*2 - 1) / Math.sqrt(NH);  // Initialize weights to random values within [-(1/sqrt(NH)), 1/sqrt(NH)]
                dWO[i][j] = 0;  // Initialize weight changes to 0
            }
        }
    }


    // Activation function for hidden units - tanh
    private double tanh(double x) {
        return Math.tanh(x);
    }


    // Derivative of tanh
    private double tanhD(double x) {
        double tanhX = Math.tanh(x);
        return 1.0 - tanhX * tanhX;
    }


    // Activation function for output units - sigmoid
    private double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }


    // Derivative of sigmoid
    private double sigmoidD(double x) {
        double sigX = sigmoid(x);
        return sigX * (1.0 - sigX);
    }


    // Forward pass. Given input, computes output of hidden layer, stored in H.
    // Then computes output of output layer, stored in O.
    private void forward(double[] input) throws IllegalArgumentException {
        // Check input size
        if (input.length != NI) {
            throw new IllegalArgumentException("Input size does not match number of inputs.");
        }

        // Compute activations and outputs for hidden layer
        for (int i = 0; i < NH; i++) {
            ZH[i] = BH[i];  // Start with bias
            for (int j = 0; j < NI; j++) {
                ZH[i] += WH[i][j] * input[j];  // Weighted sum
            }
            H[i] = tanh(ZH[i]);  // Apply tanh activation
        }

        // Compute activations and outputs for output layer
        for (int i = 0; i < NO; i++) {
            ZO[i] = BO[i];  // Start with bias
            for (int j = 0; j < NH; j++) {
                ZO[i] += WO[i][j] * H[j];  // Weighted sum
            }
            O[i] = sigmoid(ZO[i]);  // Apply sigmoid activation
        }
    }


    // Backwards pass. Given target output, computes weight changes dWO, dWH, dBO, dBH
    // Returns error for output compared to target.
    private double backwards(double[] input, double[] target) throws IllegalArgumentException {
        // Check input size
        if (input.length != NI) {
            throw new IllegalArgumentException("Input size does not match number of inputs.");
        }
        // Check target size
        if (target.length != NO) {
            throw new IllegalArgumentException("Target size does not match number of outputs.");
        }

        double error = 0.0;
        double[] deltaO = new double[NO]; // Store output layer deltas
        // Compute output layer deltas and weight changes
        for (int i = 0; i < NO; i++) {
            double err = target[i] - O[i];
            error += 0.5 * err * err;  // Accumulate squared error

            double delta = err * sigmoidD(ZO[i]);
            deltaO[i] = delta;  // Store delta for output unit i
            dBO[i] += delta;     // Accumulate bias change (bias change is like output change, but input is 1)
            for (int j = 0; j < NH; j++) {
                dWO[i][j] += delta * H[j];   // Accumulate weight change (learning rate will be taken care of in updateWeights method)
            }
        }

        // Compute hidden layer deltas and weight changes
        for (int i = 0; i < NH; i++) {
            double sum = 0.0;
            for (int j = 0; j < NO; j++) {
                sum += deltaO[j] * WO[j][i];  // Sum over output deltas weighted by output weights
            }
            double delta = sum * tanhD(ZH[i]);
            dBH[i] += delta;     // Accumulate bias change
            for (int j = 0; j < NI; j++) {
                dWH[i][j] += delta * input[j];   // Accumulate weight change
            }
        }
        return error;
    }


    // Update weights and biases using accumulated changes and learning rate
    private void updateWeights(double learningRate) {
        // Update weights and biases for hidden layer
        for (int i = 0; i < NH; i++) {
            BH[i] += learningRate * dBH[i];  // Update bias
            dBH[i] = 0;   // Reset accumulated change

            for (int j = 0; j < NI; j++) {
                WH[i][j] += learningRate * dWH[i][j];  // Update weight
                dWH[i][j] = 0;   // Reset accumulated change
            }
        }

        // Update weights and biases for output layer
        for (int i = 0; i < NO; i++) {
            BO[i] += learningRate * dBO[i];  // Update bias
            dBO[i] = 0;   // Reset accumulated change

            for (int j = 0; j < NH; j++) {
                WO[i][j] += learningRate * dWO[i][j];  // Update weight
                dWO[i][j] = 0;   // Reset accumulated change
            }
        }
    }


    // Train MLP for one epoch using training examples 
    // inputs is array of size numExamples x NI, targets is array of size numExamples x NO
    // updateFreq indicates how many times during one epoch to update weights
    // Returns error after one epoch
    private double oneEpoch(double[][] inputs, double[][] targets, double learningRate, int updateFreq) {
        double error = 0.0;
        int interval = (int) Math.ceil(inputs.length / updateFreq);     // Example interval for weight updates

        for (int p = 0; p < inputs.length; p++) {
            forward(inputs[p]);
            error += backwards(inputs[p], targets[p]);

            if ((p + 1) % interval == 0 || p == inputs.length - 1) {    // Update weights at specified interval or at end of epoch
                updateWeights(learningRate);
            }
        }

        // Normalize error by number of examples
        error /= inputs.length;

        return error;
    }


    // Train MLP for given number of epochs
    // Note that fileName should not include the .csv extension
    private void train(double[][] inputs, double[][] targets, double learningRate, int updateFreq, int maxEpochs, String fileName) throws IllegalArgumentException {
        // Check that number of inputs matches number of targets
        if (inputs.length != targets.length) {
            throw new IllegalArgumentException("Number of input examples does not match number of target examples.");
        }

        // Check that each input and target has correct size
        for (int p = 0; p < inputs.length; p++) {
            if (inputs[p].length != NI) {
                throw new IllegalArgumentException("Input size of example " + p + " does not match number of inputs.");
            }
            if (targets[p].length != NO) {
                throw new IllegalArgumentException("Target size of example " + p + " does not match number of outputs.");
            }
        }

        // Write error for each epoch to a CSV file
        try (java.io.PrintWriter writer = new java.io.PrintWriter(new java.io.FileWriter(fileName+".csv"))) {
            // Write training parameters at top of file
            writer.println("Number of hidden units: "+ NH);
            writer.println("Learning Rate: " + learningRate);
            writer.println("Weights updated " + updateFreq + " times per epoch");
            writer.println("Train for " + maxEpochs + " epochs");
            writer.println();

            writer.println("epoch,error");
            for (int e = 0; e < maxEpochs - 1; e++) {
                double epochError = oneEpoch(inputs, targets, learningRate, updateFreq);    // Train
                writer.println((e + 1) + "," + epochError);     // Write epoch error to file
            }
            double finalError = oneEpoch(inputs, targets, learningRate, updateFreq);    // Final epoch
            writer.println((maxEpochs) + "," + finalError);

            System.out.println("Epoch errors written to " + fileName+".csv");
            System.out.println("Final training error: " + finalError);  // Print final training error to terminal
        } catch (java.io.IOException ex) {
            System.err.println("Error writing to CSV: " + ex.getMessage());
        }
    }


    // Predict output for given input
    private double[] predict(double[] input) {
        forward(input);
        System.out.println("Predicted output: " + Arrays.toString(O));
        return O;
    }


    // Test SineMLP using test data. Print accumulated error.
    private void SineAccuracy(double[][] inputs, double[][] targets) throws IllegalArgumentException {
        // Check that number of inputs matches number of targets
        if (inputs.length != targets.length) {
            throw new IllegalArgumentException("Number of input examples does not match number of target examples.");
        }

        // Check that each input and target has correct size
        for (int p = 0; p < inputs.length; p++) {
            if (inputs[p].length != NI) {
                throw new IllegalArgumentException("Input size of example " + p + " does not match number of inputs.");
            }
            if (targets[p].length != NO) {
                throw new IllegalArgumentException("Target size of example " + p + " does not match number of outputs.");
            }
        }


        double error = 0.0; 

        // Compute output for each example and acculuate error.
        for (int p = 0; p < inputs.length; p++) {
            forward(inputs[p]);

            for (int i = 0; i < NO; i++) {
                // Accumulate squared error
                double err = targets[p][i] - O[i];
                error += 0.5 * err * err;  // Accumulate squared error
            }
        }

        // Normalize error by number of examples
        error /= inputs.length;

        System.out.println("Test error: " + error);
    }


    // Test LetterMLP using test data. Print accumulated error and percentage correct.
    private void LetterAccuracy(double[][] inputs, double[][] targets) throws IllegalArgumentException {
        // Check that number of inputs matches number of targets
        if (inputs.length != targets.length) {
            throw new IllegalArgumentException("Number of input examples does not match number of target examples.");
        }

        // Check that each input and target has correct size
        for (int p = 0; p < inputs.length; p++) {
            if (inputs[p].length != NI) {
                throw new IllegalArgumentException("Input size of example " + p + " does not match number of inputs.");
            }
            if (targets[p].length != NO) {
                throw new IllegalArgumentException("Target size of example " + p + " does not match number of outputs.");
            }
        }


        double error = 0.0; 
        int correct = 0;

        // Compute output for each example and acculuate error.
        for (int p = 0; p < inputs.length; p++) {
            forward(inputs[p]);

            int predictedClass = 0;
            int targetClass = 0;

            for (int i = 0; i < NO; i++) {
                // Accumulate squared error
                double err = targets[p][i] - O[i];
                error += 0.5 * err * err;  // Accumulate squared error

                // Find predicted class (index with max output)
                if (O[i] > O[predictedClass]) {
                    predictedClass = i;
                }

                // Find target class (index with 1 in one-hot encoding)
                if (targets[p][i] == 1.0) {
                    targetClass = i;
                }
            }

            // Check if prediction matches target
            if (predictedClass == targetClass) {
                correct++;
            }
        }

        // Normalize error by number of examples
        error /= inputs.length;

        System.out.println("Test error: " + error);
        System.out.println("Test accuracy: " + ((double) correct / inputs.length * 100) + "%");
    }


    // XOR Test
    public static void XORTest() {
        int NI = 2;     // Number of inputs
        int NH = 5;     // Number of hidden units
        int NO = 1;     // Number of outputs
        int seed = 111;   // Random seed
        double learningRate = 0.1;
        int updateFreq = 1;     // How many times to update weights per epoch
        int maxEpochs = 2000;   // How many epochs to train
        String fileName = "XOR_Training_Error";     // Name of file containing training error

        MLP XORMLP = new MLP(NI, NH, NO, seed);

        // XOR training data
        double[][] inputs = {
            {0.0, 0.0},
            {0.0, 1.0},
            {1.0, 0.0},
            {1.0, 1.0}
        };

        double[][] targets = {
            {0.0},
            {1.0},
            {1.0},
            {0.0}
        };

        // Train MLP on XOR data. Training error is written to XOR_Training_Error.csv
        XORMLP.train(inputs, targets, learningRate, updateFreq, maxEpochs, fileName);

        // Check if MLP predicts all examples correctly. Predicted outputs are printed to terminal
        for (int p = 0; p < inputs.length; p++) {
            XORMLP.predict(inputs[p]);
        }
    }


    // Sine of Components Test
    public static void SineTest() {
        long startTime = System.currentTimeMillis();
        System.out.println("Starting Sine of Components Test...");

        int NI = 4;     // Number of inputs
        int NH = 4;     // Number of hidden units
        int NO = 1;     // Number of outputs
        int seed = 5;   // Random seed
        double learningRate = 0.1;
        int updateFreq = 20;     // How many times to update weights per epoch
        int maxEpochs = 20;   // How many epochs to train
        String fileName = "Sine_Training_Error";    // Name of file containing training error

        MLP SineMLP = new MLP(NI, NH, NO, seed);

        Random rand_gen = new Random(15);

        // Generate training data
        double[][] inputsTrain = new double[400][NI];
        double[][] targetsTrain = new double[400][NO];
        for (int i = 0; i < 400; i++) {
            inputsTrain[i] = new double[NI];
            for (int j = 0; j < 4; j++) {
                inputsTrain[i][j] = rand_gen.nextDouble()*2 - 1;
            }
            targetsTrain[i][0] = Math.sin(inputsTrain[i][0] - inputsTrain[i][1] + inputsTrain[i][2] - inputsTrain[i][3]);
        }

        // Generate test data
        double[][] inputsTest = new double[100][NI];
        double[][] targetsTest = new double[100][NO];
        for (int i = 0; i < 100; i++) {
            inputsTest[i] = new double[NI];
            for (int j = 0; j < 4; j++) {
                inputsTest[i][j] = rand_gen.nextDouble()*2 - 1;
            }
            targetsTest[i][0] = Math.sin(inputsTest[i][0] - inputsTest[i][1] + inputsTest[i][2] - inputsTest[i][3]);
        }

        // Train SineMLP on training data. Training error is written to Sine_Training_Error.csv
        SineMLP.train(inputsTrain, targetsTrain, learningRate, updateFreq, maxEpochs, fileName);

        // Test SineMLP on test data. Error is printed to terminal
        SineMLP.SineAccuracy(inputsTest, targetsTest);

        // Print elapsed time
        long endTime = System.currentTimeMillis();
        long elapsedTime = (endTime - startTime)/1000;  // in seconds
        System.out.println("Testing Complete. Total execution time " + elapsedTime + " s.");
    }


    // Letters test
    public static void LetterTest() {
        long startTime = System.currentTimeMillis();
        System.out.println("Starting Letter Recognition Test...");

        int NI = 16;     // Number of inputs
        int NH = 10;     // Number of hidden units
        int NO = 26;     // Number of outputs
        int seed = 26;   // Random seed
        double learningRate = 0.2;
        int updateFreq = 500;     // How many times to update weights per epoch
        int maxEpochs = 1000;   // How many epochs to train
        String fileName = "Letter_Training_Error_02";    // Name of file containing training error

        MLP LetterMLP = new MLP(NI, NH, NO, seed);

        // Read letter data from data file
        String path = "letter+recognition/letter-recognition.data";
        List<String> lines;
        try {
            lines = Files.readAllLines(Paths.get(path));
        } catch (IOException ex) {
            System.err.println("Cannot read " + path);
            return;
        }

        // Process data into inputs and targets
        double[][] inputs = new double[lines.size()][NI];
        double[][] targets = new double[lines.size()][NO];
        for (int i = 0; i < lines.size(); i++) {
            String[] attributes = lines.get(i).split(",");

            // First attribute is letter
            char letter = attributes[0].charAt(0);
            int letterIndex = letter - 'A';   // Map A-Z to 0-25

            // One-hot encoding for target
            targets[i] = new double[NO];
            for (int j = 0; j < NO; j++) {
                if (j == letterIndex) targets[i][j] = 1.0;
                else targets[i][j] = 0.0;
            }

            // Next 16 attributes are inputs
            inputs[i] = new double[NI];
            for (int j = 0; j < NI; j++) {
                inputs[i][j] = Double.parseDouble(attributes[j + 1]) / 15.0;  // Normalize to [0,1] as max value is 15
            }
        }

        // Split into 80% training data and 20% test data
        int trainSize = (int) (0.8 * inputs.length);
        double[][] inputsTrain = Arrays.copyOfRange(inputs, 0, trainSize);
        double[][] targetsTrain = Arrays.copyOfRange(targets, 0, trainSize);
        double[][] inputsTest = Arrays.copyOfRange(inputs, trainSize, inputs.length);
        double[][] targetsTest = Arrays.copyOfRange(targets, trainSize, targets.length);

        // Train LetterMLP on training data. Training error is written to Letter_Training_Error.csv
        LetterMLP.train(inputsTrain, targetsTrain, learningRate, updateFreq, maxEpochs, fileName);

        // Test LetterMLP on test data. Error and accuracy are printed to terminal
        LetterMLP.LetterAccuracy(inputsTest, targetsTest);

        // Print elapsed time
        long endTime = System.currentTimeMillis();
        long elapsedTime = (endTime - startTime)/1000;  // in seconds
        System.out.println("Testing Complete. Total execution time " + elapsedTime + " s.");
    }




    public static void main(String[] args) {
        String mode = new String();

        if (args.length > 0) mode = args[0].toLowerCase();
        else mode = "xor";
        switch (mode) {
            case "xor": XORTest(); break;
            case "sine": SineTest(); break;
            case "letter": LetterTest(); break;
            default: System.out.println("Usage: java MLPAssignment [xor|sine|letter]");
        }
    }
}
