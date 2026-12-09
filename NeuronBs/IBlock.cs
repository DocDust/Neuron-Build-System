using MathNet.Numerics;
using System;
using MathNet.Numerics.LinearAlgebra;

namespace NeuronBS
{
    public interface IBlock
    {
        Vector<double> GetOutput(params Vector<double>[] inputs);

        public void ResetMemory();

        public List<Vector<double>> DoGDStep(List<Vector<double>> LocalLossGradientsWrtBlockOutput);
    }
}
