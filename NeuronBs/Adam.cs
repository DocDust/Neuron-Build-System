using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuronBS
{
    public class Adam : Optimizer
    {
        private Matrix<double> momentum;
        private Matrix<double> v;
        private double beta1;
        private double beta2;
        private double lr;
        private int t = 1;
        private double epsilon = 1e-8;
        private int outputLength;
        private int inputLength;

        public Adam(int outputLength, int inputLength, double lr = 0.01,
                    double beta1 = 0.9, double beta2 = 0.999)
        {
            momentum = Matrix<double>.Build.Dense(outputLength, inputLength);
            v = Matrix<double>.Build.Dense(outputLength, inputLength);
            this.beta1 = beta1;
            this.beta2 = beta2;
            this.lr = lr;
            this.outputLength = outputLength;
            this.inputLength = inputLength;
        }

        public Matrix<double> GetWeightsDeltas(Matrix<double> weightsGradients)
        {
            momentum = momentum * beta1 + (1 - beta1) * weightsGradients;
            v = v * beta2 + (1 - beta2) * weightsGradients.PointwiseMultiply(weightsGradients);

            var m_hat = momentum / (1 - Math.Pow(beta1, t));
            var v_hat = v / (1 - Math.Pow(beta2, t));

            var deltas = -lr * (m_hat.PointwiseDivide(v_hat.PointwisePower(0.5) + epsilon));

            t++;

            return deltas;
        }

        public void ResetMemory()
        {
            momentum = Matrix<double>.Build.Dense(outputLength, inputLength);
            v = Matrix<double>.Build.Dense(outputLength, inputLength);
        }

        public AdamState GetState()
        {
            return new AdamState
            {
                Momentum = SerializationHelpers.ToJagged(momentum),
                V = SerializationHelpers.ToJagged(v),
                T = t
            };
        }

        public void SetState(AdamState state)
        {
            if (state == null) return;
            momentum = SerializationHelpers.FromJagged(state.Momentum);
            v = SerializationHelpers.FromJagged(state.V);
            t = state.T;
        }
    }
}