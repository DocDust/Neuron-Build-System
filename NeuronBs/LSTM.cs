using MathNet.Numerics.LinearAlgebra;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuronBS
{
    public class LSTM : IBlock
    {
        private NeuronLayer[] valveLayers;

        private Optimizer outputOptimizer;
        private Optimizer inputTanhOptimizer;
        private Optimizer inputSigmoidOptimizer;
        private Optimizer forgetOptimizer;
        private int valvesInputLength;
        private int valvesOutputLength;

        private List<Vector<double>> c = new List<Vector<double>>();
        private List<Vector<double>> h = new List<Vector<double>>();
        private List<Vector<double>> outputSigmoid = new List<Vector<double>>();
        private List<Vector<double>> inputTanh = new List<Vector<double>>();
        private List<Vector<double>> inputSigmoid = new List<Vector<double>>();
        private List<Vector<double>> forgetSigmoid = new List<Vector<double>>();
        private List<Vector<double>> input = new List<Vector<double>>();

        private int currentTimestep = 1;

        public int InputLength => valvesInputLength - valvesOutputLength;
        public int OutputLength => valvesOutputLength;

        public LSTM(int inputLength, int outputLength,
                    Optimizer? outputOptimizer = null,
                    Optimizer? inputTanhOptimizer = null,
                    Optimizer? inputSigmoidOptimizer = null,
                    Optimizer? forgetOptimizer = null)
        {
            valvesInputLength = inputLength + outputLength;
            valvesOutputLength = outputLength;

            this.outputOptimizer = outputOptimizer ?? new Adam(valvesOutputLength, valvesInputLength);
            this.inputTanhOptimizer = inputTanhOptimizer ?? new Adam(valvesOutputLength, valvesInputLength);
            this.inputSigmoidOptimizer = inputSigmoidOptimizer ?? new Adam(valvesOutputLength, valvesInputLength);
            this.forgetOptimizer = forgetOptimizer ?? new Adam(valvesOutputLength, valvesInputLength);

            h.Add(Vector<double>.Build.Dense(valvesOutputLength));
            c.Add(Vector<double>.Build.Dense(valvesOutputLength));
            outputSigmoid.Add(Vector<double>.Build.Dense(valvesOutputLength));
            inputTanh.Add(Vector<double>.Build.Dense(valvesOutputLength));
            inputSigmoid.Add(Vector<double>.Build.Dense(valvesOutputLength));
            forgetSigmoid.Add(Vector<double>.Build.Dense(valvesOutputLength));
            input.Add(Vector<double>.Build.Dense(valvesInputLength));

            valveLayers = new[] {
                new NeuronLayer(valvesOutputLength, valvesInputLength, x => x.Map(v => 1.0/(1.0+Math.Exp(-v)))),
                new NeuronLayer(valvesOutputLength, valvesInputLength, x => x.Map(v => 1.0/(1.0+Math.Exp(-v)))),
                new NeuronLayer(valvesOutputLength, valvesInputLength, x => x.PointwiseTanh()),
                new NeuronLayer(valvesOutputLength, valvesInputLength, x => x.Map(v => 1.0/(1.0+Math.Exp(-v))))
            };

            Configure();
        }

        public Vector<double> GetOutput(params Vector<double>[] inputs)
        {
            var c = this.c[currentTimestep - 1];
            var h = this.h[currentTimestep - 1];

            var input = inputs[0];
            input = Vector<double>.Build.DenseOfEnumerable(h.Concat(input));
            this.input.Add(input);

            var forgetValues = valveLayers[0].GetOutput(input);
            forgetSigmoid.Add(forgetValues);
            c = c.Map2((x, y) => x * y, forgetValues);

            var inputSigmoidValues = valveLayers[1].GetOutput(input);
            var inputTanhValues = valveLayers[2].GetOutput(input);
            inputSigmoid.Add(inputSigmoidValues);
            inputTanh.Add(inputTanhValues);
            var inputValues = inputSigmoidValues.Map2((x, y) => x * y, inputTanhValues);
            c = c.Map2((x, y) => x + y, inputValues);

            var outputSigmoidValues = valveLayers[3].GetOutput(input);
            var outputTanhValues = c.Map(x => Math.Tanh(x));
            h = outputTanhValues.Map2((x, y) => x * y, outputSigmoidValues);

            this.c.Add(c);
            this.h.Add(h);
            outputSigmoid.Add(outputSigmoidValues);
            currentTimestep++;

            return h;
        }

        public void ResetMemory()
        {
            h.Clear();
            c.Clear();
            h.Add(Vector<double>.Build.Dense(valvesOutputLength));
            c.Add(Vector<double>.Build.Dense(valvesOutputLength));

            outputSigmoid.Clear();
            outputSigmoid.Add(Vector<double>.Build.Dense(valvesOutputLength));

            inputTanh.Clear();
            inputTanh.Add(Vector<double>.Build.Dense(valvesOutputLength));

            inputSigmoid.Clear();
            inputSigmoid.Add(Vector<double>.Build.Dense(valvesOutputLength));

            forgetSigmoid.Clear();
            forgetSigmoid.Add(Vector<double>.Build.Dense(valvesOutputLength));

            input.Clear();
            input.Add(Vector<double>.Build.Dense(valvesInputLength));

            currentTimestep = 1;
        }

        public List<Vector<double>> DoGDStep(List<Vector<double>> LocalLossGradientsWrtBlockOutput)
        {
            var outputSigmoidGradients = Matrix<double>.Build.Dense(valvesOutputLength, valvesInputLength);
            var inputTanhGradients = Matrix<double>.Build.Dense(valvesOutputLength, valvesInputLength);
            var inputSigmoidGradients = Matrix<double>.Build.Dense(valvesOutputLength, valvesInputLength);
            var forgetSigmoidGradients = Matrix<double>.Build.Dense(valvesOutputLength, valvesInputLength);

            var GlobalLossGradientWrtFutureHs = Vector<double>.Build.Dense(valvesOutputLength);
            var GlobalLossGradientWrtFutureCs = Vector<double>.Build.Dense(valvesOutputLength);

            List<Vector<double>> LocalLossGradientsWrtBlockInput = new();

            Vector<double> deltaHt;

            for (int t = currentTimestep - 1; t >= 1; t--)
            {
                deltaHt = LocalLossGradientsWrtBlockOutput[t] + GlobalLossGradientWrtFutureHs;

                outputSigmoidGradients += GetOutputSigmoidGradients(deltaHt, t);
                inputTanhGradients += GetInputTanhGradients(deltaHt, GlobalLossGradientWrtFutureCs, t);
                inputSigmoidGradients += GetInputSigmoidGradients(deltaHt, GlobalLossGradientWrtFutureCs, t);
                forgetSigmoidGradients += GetForgetSigmoidGradients(deltaHt, GlobalLossGradientWrtFutureCs, t);

                Vector<double> htGradientWrtxtThroughOutputSigmoid;
                Vector<double> htGradientWrtxtThroughInputTanh;
                Vector<double> htGradientWrtxtThroughInputSigmoid;
                Vector<double> htGradientWrtxtThroughForgetSigmoid;

                GlobalLossGradientWrtFutureHs = GetHpreviousGradientWrtHtThroughOutputSigmoid(deltaHt, t, out htGradientWrtxtThroughOutputSigmoid) +
                                                GetHpreviousGradientWrtHtThroughInputTanh(deltaHt, GlobalLossGradientWrtFutureCs,
                                                                                          t, out htGradientWrtxtThroughInputTanh) +
                                                GetHpreviousGradientWrtHtThroughInputSigmoid(deltaHt, GlobalLossGradientWrtFutureCs,
                                                                                             t, out htGradientWrtxtThroughInputSigmoid) +
                                                GetHpreviousGradientWrtHtThroughForgetSigmoid(deltaHt, GlobalLossGradientWrtFutureCs,
                                                                                              t, out htGradientWrtxtThroughForgetSigmoid);

                GlobalLossGradientWrtFutureCs = GetCpreviousGradientWrtCt(deltaHt, GlobalLossGradientWrtFutureCs, t);

                LocalLossGradientsWrtBlockInput.Add(htGradientWrtxtThroughOutputSigmoid +
                                                    htGradientWrtxtThroughInputTanh +
                                                    htGradientWrtxtThroughInputSigmoid +
                                                    htGradientWrtxtThroughForgetSigmoid);
            }

            valveLayers[0].IncreaseWeights(forgetOptimizer.GetWeightsDeltas(forgetSigmoidGradients));
            valveLayers[1].IncreaseWeights(inputSigmoidOptimizer.GetWeightsDeltas(inputSigmoidGradients));
            valveLayers[2].IncreaseWeights(inputTanhOptimizer.GetWeightsDeltas(inputTanhGradients));
            valveLayers[3].IncreaseWeights(outputOptimizer.GetWeightsDeltas(outputSigmoidGradients));

            valveLayers[0].ResetMemory();
            valveLayers[1].ResetMemory();
            valveLayers[2].ResetMemory();
            valveLayers[3].ResetMemory();

            LocalLossGradientsWrtBlockInput.Add(Vector<double>.Build.Dense(valvesInputLength - valvesOutputLength));
            LocalLossGradientsWrtBlockInput.Reverse();
            return LocalLossGradientsWrtBlockInput;
        }

        private Vector<double> GetCpreviousGradientWrtCt(Vector<double> GlobalLossGradientWrtHt,
                                                         Vector<double> GlobalLossGradientWrtCt,
                                                         int timestepIndex)
        {
            var e = this.c[timestepIndex].PointwiseTanh();
            Vector<double> a = GlobalLossGradientWrtHt.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> b = a.PointwiseMultiply((e.PointwiseMultiply(e)).Map(x => 1 - x));
            b += GlobalLossGradientWrtCt;

            return b.PointwiseMultiply(forgetSigmoid[timestepIndex]);
        }

        private Vector<double> GetHpreviousGradientWrtHtThroughOutputSigmoid(Vector<double> GlobalLossGradientWrtht,
                                                                             int timestepIndex,
                                                                             out Vector<double> LocalLossGradientWrtXt)
        {
            Vector<double> a = GlobalLossGradientWrtht.PointwiseMultiply(this.c[timestepIndex].PointwiseTanh());
            Vector<double> b = a.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> c = b.PointwiseMultiply(outputSigmoid[timestepIndex].Map(x => 1 - x));

            var gradWrtOutputSigmoid = valveLayers[3].WeightsMatrix.Transpose() * c;

            LocalLossGradientWrtXt = gradWrtOutputSigmoid.SubVector(valvesOutputLength, gradWrtOutputSigmoid.Count - valvesOutputLength);

            return gradWrtOutputSigmoid.SubVector(0, valvesOutputLength);
        }

        private Vector<double> GetHpreviousGradientWrtHtThroughInputTanh(Vector<double> GlobalLossGradientWrtHt,
                                                                         Vector<double> GlobalLossGradientWrtCt,
                                                                         int timestepIndex,
                                                                         out Vector<double> LocalLossGradientWrtXt)
        {
            var e = this.c[timestepIndex].PointwiseTanh();
            Vector<double> a = GlobalLossGradientWrtHt.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> b = a.PointwiseMultiply((e.PointwiseMultiply(e)).Map(x => 1 - x));
            b += GlobalLossGradientWrtCt;
            Vector<double> c = b.PointwiseMultiply(inputSigmoid[timestepIndex]);
            Vector<double> d = c.PointwiseMultiply((inputTanh[timestepIndex].PointwiseMultiply(inputTanh[timestepIndex])).Map(x => 1 - x));

            var gradWrtInputTanh = valveLayers[2].WeightsMatrix.Transpose() * d;

            LocalLossGradientWrtXt = gradWrtInputTanh.SubVector(valvesOutputLength, gradWrtInputTanh.Count - valvesOutputLength);

            return gradWrtInputTanh.SubVector(0, valvesOutputLength);
        }

        private Vector<double> GetHpreviousGradientWrtHtThroughInputSigmoid(Vector<double> GlobalLossGradientWrtHt,
                                                                            Vector<double> GlobalLossGradientWrtCt,
                                                                            int timestepIndex,
                                                                            out Vector<double> LocalLossGradientWrtXt)
        {
            var e = this.c[timestepIndex].PointwiseTanh();
            Vector<double> a = GlobalLossGradientWrtHt.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> b = a.PointwiseMultiply((e.PointwiseMultiply(e)).Map(x => 1 - x));
            b += GlobalLossGradientWrtCt;
            Vector<double> c = b.PointwiseMultiply(inputTanh[timestepIndex]);
            Vector<double> d = c.PointwiseMultiply(inputSigmoid[timestepIndex]);
            Vector<double> f = d.PointwiseMultiply(inputSigmoid[timestepIndex].Map(x => 1 - x));

            var gradWrtInputSigmoid = valveLayers[1].WeightsMatrix.Transpose() * f;

            LocalLossGradientWrtXt = gradWrtInputSigmoid.SubVector(valvesOutputLength, gradWrtInputSigmoid.Count - valvesOutputLength);

            return gradWrtInputSigmoid.SubVector(0, valvesOutputLength);
        }

        private Vector<double> GetHpreviousGradientWrtHtThroughForgetSigmoid(Vector<double> GlobalLossGradientWrtHt,
                                                                             Vector<double> GlobalLossGradientWrtCt,
                                                                             int timestepIndex,
                                                                             out Vector<double> LocalLossGradientWrtXt)
        {
            var e = this.c[timestepIndex].PointwiseTanh();
            Vector<double> a = GlobalLossGradientWrtHt.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> b = a.PointwiseMultiply((e.PointwiseMultiply(e)).Map(x => 1 - x));
            b += GlobalLossGradientWrtCt;
            Vector<double> c = b.PointwiseMultiply(this.c[timestepIndex - 1]);
            Vector<double> d = c.PointwiseMultiply(forgetSigmoid[timestepIndex]);
            Vector<double> f = d.PointwiseMultiply(forgetSigmoid[timestepIndex].Map(x => 1 - x));

            var gradWrtForgetSigmoid = valveLayers[0].WeightsMatrix.Transpose() * f;

            LocalLossGradientWrtXt = gradWrtForgetSigmoid.SubVector(valvesOutputLength, gradWrtForgetSigmoid.Count - valvesOutputLength);

            return gradWrtForgetSigmoid.SubVector(0, valvesOutputLength);
        }

        private void Configure()
        {
            valveLayers[0].SetBias(Vector<double>.Build.Dense(valvesOutputLength, 1.5));
            valveLayers[1].SetBias(Vector<double>.Build.Dense(valvesOutputLength, 0.1));
            valveLayers[2].SetBias(Vector<double>.Build.Dense(valvesOutputLength, 0.1));
            valveLayers[3].SetBias(Vector<double>.Build.Dense(valvesOutputLength, 0.1));
        }

        private Matrix<double> GetOutputSigmoidGradients(Vector<double> GlobalLossGradientWrtht,
                                                         int timestepIndex)
        {
            Vector<double> a = GlobalLossGradientWrtht.PointwiseMultiply(this.c[timestepIndex].PointwiseTanh());
            Vector<double> b = a.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> c = b.PointwiseMultiply(outputSigmoid[timestepIndex].Map(x => 1 - x));

            return c.OuterProduct(input[timestepIndex]);
        }

        private Matrix<double> GetInputTanhGradients(Vector<double> GlobalLossGradientWrtHt,
                                                     Vector<double> GlobalLossGradientWrtCt,
                                                     int timestepIndex)
        {
            var e = this.c[timestepIndex].PointwiseTanh();
            Vector<double> a = GlobalLossGradientWrtHt.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> b = a.PointwiseMultiply((e.PointwiseMultiply(e)).Map(x => 1 - x));
            b += GlobalLossGradientWrtCt;
            Vector<double> c = b.PointwiseMultiply(inputSigmoid[timestepIndex]);
            Vector<double> d = c.PointwiseMultiply((inputTanh[timestepIndex].PointwiseMultiply(inputTanh[timestepIndex])).Map(x => 1 - x));

            return d.OuterProduct(input[timestepIndex]);
        }

        private Matrix<double> GetInputSigmoidGradients(Vector<double> GlobalLossGradientWrtHt,
                                                        Vector<double> GlobalLossGradientWrtCt,
                                                        int timestepIndex)
        {
            var e = this.c[timestepIndex].PointwiseTanh();
            Vector<double> a = GlobalLossGradientWrtHt.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> b = a.PointwiseMultiply((e.PointwiseMultiply(e)).Map(x => 1 - x));
            b += GlobalLossGradientWrtCt;
            Vector<double> c = b.PointwiseMultiply(inputTanh[timestepIndex]);
            Vector<double> d = c.PointwiseMultiply(inputSigmoid[timestepIndex]);
            Vector<double> f = d.PointwiseMultiply(inputSigmoid[timestepIndex].Map(x => 1 - x));

            return f.OuterProduct(input[timestepIndex]);
        }

        private Matrix<double> GetForgetSigmoidGradients(Vector<double> GlobalLossGradientWrtHt,
                                                         Vector<double> GlobalLossGradientWrtCt,
                                                         int timestepIndex)
        {
            var e = this.c[timestepIndex].PointwiseTanh();
            Vector<double> a = GlobalLossGradientWrtHt.PointwiseMultiply(outputSigmoid[timestepIndex]);
            Vector<double> b = a.PointwiseMultiply((e.PointwiseMultiply(e)).Map(x => 1 - x));
            b += GlobalLossGradientWrtCt;
            Vector<double> c = b.PointwiseMultiply(this.c[timestepIndex - 1]);
            Vector<double> d = c.PointwiseMultiply(forgetSigmoid[timestepIndex]);
            Vector<double> f = d.PointwiseMultiply(forgetSigmoid[timestepIndex].Map(x => 1 - x));

            return f.OuterProduct(input[timestepIndex]);
        }

        public LSTMSaveData Save()
        {
            return new LSTMSaveData
            {
                InputLength = InputLength,
                OutputLength = OutputLength,
                Forget = valveLayers[0].Save(),
                InputSigmoid = valveLayers[1].Save(),
                InputTanh = valveLayers[2].Save(),
                Output = valveLayers[3].Save()
            };
        }

        public void LoadFrom(LSTMSaveData data)
        {
            valveLayers[0].LoadFrom(data.Forget);
            valveLayers[1].LoadFrom(data.InputSigmoid);
            valveLayers[2].LoadFrom(data.InputTanh);
            valveLayers[3].LoadFrom(data.Output);
        }
    }
}