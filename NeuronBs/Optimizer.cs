using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Complex;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuronBS
{
    public interface Optimizer
    {
        public Matrix<double> GetWeightsDeltas(Matrix<double> weightsGradients);
    }
}
