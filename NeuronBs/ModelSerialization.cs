using System.Text.Json;
using MathNet.Numerics.LinearAlgebra;

namespace NeuronBS
{
    public class AdamState
    {
        public double[][] Momentum { get; set; }
        public double[][] V { get; set; }
        public int T { get; set; }
    }

    public class NeuronLayerSaveData
    {
        public int InputLength { get; set; }
        public int OutputLength { get; set; }
        public double[][] Weights { get; set; }
        public double[] Bias { get; set; }
        public AdamState OptimizerState { get; set; }
    }

    public class LSTMSaveData
    {
        public int InputLength { get; set; }
        public int OutputLength { get; set; }
        public NeuronLayerSaveData Forget { get; set; }
        public NeuronLayerSaveData InputSigmoid { get; set; }
        public NeuronLayerSaveData InputTanh { get; set; }
        public NeuronLayerSaveData Output { get; set; }
    }

    public class ModelMeta
    {
        public string[] BlockTypes { get; set; }
        public int[] InputLengths { get; set; }
        public int[] OutputLengths { get; set; }
    }

    public class VocabularySaveData
    {
        public string[] Chars { get; set; }
    }

    public static class SerializationHelpers
    {
        public static double[][] ToJagged(Matrix<double> m)
        {
            var result = new double[m.RowCount][];
            for (int i = 0; i < m.RowCount; i++)
            {
                result[i] = new double[m.ColumnCount];
                for (int j = 0; j < m.ColumnCount; j++)
                    result[i][j] = m[i, j];
            }
            return result;
        }

        public static Matrix<double> FromJagged(double[][] data)
        {
            int rows = data.Length;
            int cols = data[0].Length;
            var m = Matrix<double>.Build.Dense(rows, cols);
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    m[i, j] = data[i][j];
            return m;
        }

        public static double[] ToArray(Vector<double> v)
        {
            var result = new double[v.Count];
            for (int i = 0; i < v.Count; i++)
                result[i] = v[i];
            return result;
        }

        public static Vector<double> FromArray(double[] data)
        {
            var v = Vector<double>.Build.Dense(data.Length);
            for (int i = 0; i < data.Length; i++)
                v[i] = data[i];
            return v;
        }
    }
}