using MathNet.Numerics.Distributions;
using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuronBS
{
    public class NeuronLayer : IBlock
    {
        private Matrix<double> weights;
        private Vector<double> bias;
        private Optimizer optimizer;
        private int outputLength;
        private int inputLength;

        private List<Vector<double>> input = new List<Vector<double>>();

        private readonly Func<Vector<double>, Vector<double>> activation;
        private readonly Func<Vector<double>, Vector<double>> activationDerivative;

        public int InputLength => inputLength;
        public int OutputLength => outputLength;

        public NeuronLayer(Matrix<double> weights,
                           Vector<double> bias,
                           Func<Vector<double>, Vector<double>>? activation = null,
                           Func<Vector<double>, Vector<double>>? activationDerivative = null,
                           Optimizer? optimizer = null)
        {
            if (weights.RowCount != bias.Count)
                throw new ArgumentException("Количество строк в матрице весов должно быть равно длине вектора сдвига");

            this.activation = activation ?? (x => x);
            Func<Vector<double>, Vector<double>> defaultDerivative = x => { return Vector<double>.Build.Dense(outputLength, 1.0); };
            this.activationDerivative = activationDerivative ?? defaultDerivative;
            this.optimizer = optimizer ?? new Adam(weights.RowCount, weights.ColumnCount);

            this.weights = weights;
            this.bias = bias;
            outputLength = weights.RowCount;
            inputLength = weights.ColumnCount;
            input.Add(Vector<double>.Build.Dense(inputLength));
        }

        public NeuronLayer(int outputLength,
                           int inputLength,
                           Func<Vector<double>, Vector<double>>? activation = null,
                           Func<Vector<double>, Vector<double>>? activationDerivative = null,
                           Optimizer? optimizer = null)
        {
            this.activation = activation ?? (x => x);
            Func<Vector<double>, Vector<double>> defaultDerivative = x => { return Vector<double>.Build.Dense(outputLength, 1.0); };
            this.activationDerivative = activationDerivative ?? defaultDerivative;
            this.optimizer = optimizer ?? new Adam(outputLength, inputLength);

            this.outputLength = outputLength;
            this.inputLength = inputLength;

            // Xavier/Glorot uniform: U(-sqrt(6/(fanIn+fanOut)), +sqrt(6/(fanIn+fanOut)))
            double limit = Math.Sqrt(6.0 / (inputLength + outputLength));
            weights = Matrix<double>.Build.Random(outputLength, inputLength,
                                                  new ContinuousUniform(-limit, limit));

            // bias = 0 — тогда выходы на старте центрированы, softmax ≈ равномерный
            bias = Vector<double>.Build.Dense(outputLength, 0.0);

            input.Add(Vector<double>.Build.Dense(inputLength));
        }

        public Vector<double> GetOutput(params Vector<double>[] inputs)
        {
            var hn = weights * inputs[0] + bias;
            input.Add(inputs[0]);
            return activation(hn);
        }

        public void IncreaseWeights(Matrix<double> deltas)
        {
            weights += deltas;
        }

        public List<Vector<double>> DoGDStep(List<Vector<double>> LocalLossGradientsWrtBlockOutput)
        {
            int T = LocalLossGradientsWrtBlockOutput.Count;
            List<Vector<double>> LocalLossGradientsWrtBlockInput = new();
            Matrix<double> GlobalLossGradientWrtWeights = Matrix<double>.Build.Dense(outputLength, inputLength);
            for (int t = T - 1; t >= 1; t--)
            {
                var arg = weights * input[t] + bias;
                GlobalLossGradientWrtWeights += LocalLossGradientsWrtBlockOutput[t].PointwiseMultiply(activationDerivative(arg)).OuterProduct(input[t]);
                LocalLossGradientsWrtBlockInput.Add(weights.Transpose() * LocalLossGradientsWrtBlockOutput[t].PointwiseMultiply(activationDerivative(arg)));
            }

            IncreaseWeights(optimizer.GetWeightsDeltas(GlobalLossGradientWrtWeights));
            LocalLossGradientsWrtBlockInput.Add(Vector<double>.Build.Dense(inputLength));
            LocalLossGradientsWrtBlockInput.Reverse();
            return LocalLossGradientsWrtBlockInput;
        }

        public void ResetMemory()
        {
            input = new List<Vector<double>>();
            input.Add(Vector<double>.Build.Dense(inputLength));
        }

        public void SetBias(Vector<double> bias)
        {
            this.bias = bias;
        }

        public Matrix<double> WeightsMatrix { get { return weights; } }

        public NeuronLayerSaveData Save()
        {
            var data = new NeuronLayerSaveData
            {
                InputLength = inputLength,
                OutputLength = outputLength,
                Weights = SerializationHelpers.ToJagged(weights),
                Bias = SerializationHelpers.ToArray(bias)
            };
            if (optimizer is Adam adam)
                data.OptimizerState = adam.GetState();
            return data;
        }

        public void LoadFrom(NeuronLayerSaveData data)
        {
            weights = SerializationHelpers.FromJagged(data.Weights);
            bias = SerializationHelpers.FromArray(data.Bias);
            if (data.OptimizerState != null && optimizer is Adam adam)
                adam.SetState(data.OptimizerState);
        }
    }
}