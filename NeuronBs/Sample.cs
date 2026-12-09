using System;
using System.Collections.Generic;
using MathNet.Numerics.LinearAlgebra;
using System.Text;
using System.Collections;

namespace NeuronBS
{
    public class Sample : IEnumerable<(Vector<double> X, Vector<double> Y)>
    {
        private List<Vector<double>> x;
        private List<Vector<double>> y;
        private int timestepsAmount;

        public List<Vector<double>> X { get { return x; } }
        public List<Vector<double>> Y { get { return y; } }

        public Sample()
        { 
            x = new List<Vector<double>>();
            y = new List<Vector<double>>();
            timestepsAmount = 0;
        }

        public Sample(List<Vector<double>> x,
                      List<Vector<double>> y)
        {
            if (x.Count != y.Count)
                throw new ArgumentException("Количество временных шагов в x и y должно совпадать");

            this.x = new List<Vector<double>>(x);
            this.y = new List<Vector<double>>(y);
            timestepsAmount = x.Count;
        }

        public void AddTimestep(Vector<double> x,
                                Vector<double> y)
        {
            this.x.Add(x);
            this.y.Add(y);
            timestepsAmount++;
        }

        public IEnumerator<(Vector<double> X, Vector<double> Y)> GetEnumerator()
        {
            for (int t = 0; t < timestepsAmount; t++)
                yield return (x[t], y[t]);
        }

        IEnumerator IEnumerable.GetEnumerator()
        {
            return GetEnumerator();
        }
    }
}
