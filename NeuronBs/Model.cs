using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using MathNet.Numerics.LinearAlgebra;
using System.Text;

namespace NeuronBS
{
    public class Model
    {
        private IBlock[] blocks;
        private Func<Vector<double>, Vector<double>, double> lossFunc;
        private Func<Vector<double>, Vector<double>, Vector<double>> lossFuncDerivative;

        private volatile bool _stopRequested = false;

        public Model(Func<Vector<double>, Vector<double>, double>? lossFunc = null,
                     Func<Vector<double>, Vector<double>, Vector<double>>? lossFuncDerivative = null,
                     params IBlock[] blocks)
        {
            Func<Vector<double>, Vector<double>, double> defaultLossFunc = (z, t) =>
            {
                double maxZ = z.Maximum();
                double sumExp = 0;
                for (int i = 0; i < z.Count; i++) sumExp += Math.Exp(z[i] - maxZ);
                double logSumExp = maxZ + Math.Log(sumExp);
                double dot = 0;
                for (int i = 0; i < z.Count; i++) dot += t[i] * z[i];
                return logSumExp - dot;
            };

            Func<Vector<double>, Vector<double>, Vector<double>> defaultLossFuncDerivative = (z, t) =>
            {
                double maxZ = z.Maximum();
                var exp = z.Map(v => Math.Exp(v - maxZ));
                var softmax = exp / exp.Sum();
                return softmax - t;
            };

            this.lossFunc = lossFunc ?? defaultLossFunc;
            this.lossFuncDerivative = lossFuncDerivative ?? defaultLossFuncDerivative;
            this.blocks = blocks;
        }

        public void RequestStop()
        {
            _stopRequested = true;
        }

        private void ResetStopFlag()
        {
            _stopRequested = false;
        }

        public Vector<double> GetOutput(Vector<double> input)
        {
            int n = blocks.Length;
            var output = blocks[0].GetOutput(input);
            for (int i = 1; i < n; i++) output = blocks[i].GetOutput(output);
            return output;
        }

        public void ResetAllMemory()
        {
            foreach (var block in blocks) block.ResetMemory();
        }

        public void DataFit(List<Sample> trainSamples, List<Sample> testSamples,
                            int maxEpochs = 1, bool earlyStopping = true, int patience = 2)
        {
            ResetStopFlag();
            Logger.Info($"Start training. Train samples: {trainSamples.Count}, Test samples: {testSamples.Count}, epochs: {maxEpochs}, earlyStopping: {earlyStopping}, patience: {patience}");

            string snapshotDir = Path.Combine(Path.GetTempPath(), $"lstm_snapshot_{Guid.NewGuid():N}");

            try
            {
                double bestTestLoss = EvaluateTestLoss(testSamples);
                Logger.Info($"Initial test loss: {bestTestLoss:F4} nats/char ({bestTestLoss / Math.Log(2):F4} bpc)");

                int bestEpoch = 0;
                SaveToDirectory(snapshotDir);
                int patienceCounter = 0;

                for (int epoch = 1; epoch <= maxEpochs; epoch++)
                {
                    if (_stopRequested)
                    {
                        Logger.Info("Training stopped by user request (between epochs).");
                        break;
                    }

                    double trainLoss = TrainOneEpoch(trainSamples, epoch, maxEpochs);

                    if (_stopRequested)
                    {
                        Logger.Info("Training stopped by user request (during epoch).");
                        break;
                    }

                    double testLoss = EvaluateTestLoss(testSamples);

                    Logger.Info($"Epoch {epoch}/{maxEpochs} | Train: {trainLoss:F4} nats/char ({trainLoss / Math.Log(2):F4} bpc) | Test: {testLoss:F4} nats/char ({testLoss / Math.Log(2):F4} bpc)");

                    if (testLoss < bestTestLoss)
                    {
                        bestTestLoss = testLoss;
                        bestEpoch = epoch;
                        patienceCounter = 0;
                        SaveToDirectory(snapshotDir);
                    }
                    else
                    {
                        patienceCounter++;
                        Logger.Info($"  Test loss did not improve ({patienceCounter}/{patience + 1})");

                        if (earlyStopping && patienceCounter > patience)
                        {
                            Logger.Info($"Early stopping at epoch {epoch}. Best test loss {bestTestLoss:F4} at epoch {bestEpoch}. Restoring best weights.");
                            LoadWeightsFromDirectory(snapshotDir);
                            return;
                        }
                    }
                }

                if (bestEpoch > 0 && (_stopRequested || (earlyStopping && bestEpoch < maxEpochs)))
                {
                    Logger.Info($"Restoring best weights from epoch {bestEpoch} (test loss {bestTestLoss:F4}).");
                    LoadWeightsFromDirectory(snapshotDir);
                }
                else
                {
                    Logger.Info($"Training finished. Best test loss {bestTestLoss:F4} at epoch {bestEpoch}");
                }
            }
            finally
            {
                try { if (Directory.Exists(snapshotDir)) Directory.Delete(snapshotDir, true); } catch { }
            }
        }

        private double EvaluateTestLoss(List<Sample> testSamples)
        {
            double total = 0;
            long count = 0;
            foreach (var sample in testSamples)
            {
                if (_stopRequested) break; // Ускоряем остановку
                foreach (var (xt, tt) in sample)
                {
                    var yt = GetOutput(xt);
                    total += lossFunc(yt, tt);
                    count++;
                }
                foreach (var block in blocks) block.ResetMemory();
            }
            return count > 0 ? total / count : 0;
        }

        private double TrainOneEpoch(List<Sample> trainSamples, int epoch, int maxEpochs)
        {
            double totalLoss = 0;
            long totalChars = 0;
            int counter = 0;
            var grads = new List<Vector<double>>();

            foreach (var sample in trainSamples)
            {
                if (_stopRequested) break; // Прерываем обучение посреди эпохи

                double sampleLoss = 0;
                int sampleLen = sample.X.Count;

                grads.Clear();
                grads.Add(Vector<double>.Build.Dense(sample.Y[0].Count));

                for (int t = 0; t < sampleLen; t++)
                {
                    var yt = GetOutput(sample.X[t]);
                    double l = lossFunc(yt, sample.Y[t]);
                    sampleLoss += l;
                    totalLoss += l;
                    totalChars++;
                    grads.Add(lossFuncDerivative(yt, sample.Y[t]));
                }

                for (int i = blocks.Length - 1; i >= 0; i--)
                    grads = blocks[i].DoGDStep(grads);

                foreach (var block in blocks) block.ResetMemory();

                counter++;
                if (counter % 200 == 0)
                    Logger.Info($"  Epoch {epoch}/{maxEpochs} | sample {counter}/{trainSamples.Count}: {sampleLoss / sampleLen:F4} nats/char");
            }

            return totalChars > 0 ? totalLoss / totalChars : 0;
        }

        //Save/Load
        public static string GetModelsRoot()
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            var candidates = new List<DirectoryInfo>();
            while (dir != null)
            {
                candidates.Add(dir);
                if (dir.GetFiles("*.sln").Length > 0)
                    return Path.Combine(dir.FullName, "models");
                dir = dir.Parent;
            }
            foreach (var c in candidates)
                if (c.GetFiles("*.csproj").Length > 0)
                    return Path.Combine(c.FullName, "models");
            return Path.Combine(AppContext.BaseDirectory, "models");
        }

        public void Save(string name) => SaveToDirectory(Path.Combine(GetModelsRoot(), name));
        public static Model Load(string name) => LoadFromDirectory(Path.Combine(GetModelsRoot(), name));

        public void SaveToDirectory(string dir)
        {
            Directory.CreateDirectory(dir);

            var meta = new ModelMeta
            {
                BlockTypes = new string[blocks.Length],
                InputLengths = new int[blocks.Length],
                OutputLengths = new int[blocks.Length]
            };

            for (int i = 0; i < blocks.Length; i++)
            {
                string blockPath = Path.Combine(dir, $"block_{i}.json");
                if (blocks[i] is LSTM lstm)
                {
                    meta.BlockTypes[i] = "LSTM";
                    meta.InputLengths[i] = lstm.InputLength;
                    meta.OutputLengths[i] = lstm.OutputLength;
                    File.WriteAllText(blockPath, JsonSerializer.Serialize(lstm.Save()));
                }
                else if (blocks[i] is NeuronLayer layer)
                {
                    meta.BlockTypes[i] = "NeuronLayer";
                    meta.InputLengths[i] = layer.InputLength;
                    meta.OutputLengths[i] = layer.OutputLength;
                    File.WriteAllText(blockPath, JsonSerializer.Serialize(layer.Save()));
                }
                else
                {
                    throw new NotSupportedException($"Block type {blocks[i].GetType().Name} is not supported for saving");
                }
            }

            File.WriteAllText(Path.Combine(dir, "meta.json"),
                JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));
        }

        public void LoadWeightsFromDirectory(string dir)
        {
            if (!Directory.Exists(dir))
                throw new DirectoryNotFoundException($"Snapshot dir not found: {dir}");

            var meta = JsonSerializer.Deserialize<ModelMeta>(File.ReadAllText(Path.Combine(dir, "meta.json")));

            if (meta.BlockTypes.Length != blocks.Length)
                throw new InvalidOperationException($"Block count mismatch: model has {blocks.Length}, snapshot has {meta.BlockTypes.Length}");

            for (int i = 0; i < blocks.Length; i++)
            {
                string blockPath = Path.Combine(dir, $"block_{i}.json");
                string json = File.ReadAllText(blockPath);

                if (blocks[i] is LSTM lstm && meta.BlockTypes[i] == "LSTM")
                    lstm.LoadFrom(JsonSerializer.Deserialize<LSTMSaveData>(json));
                else if (blocks[i] is NeuronLayer layer && meta.BlockTypes[i] == "NeuronLayer")
                    layer.LoadFrom(JsonSerializer.Deserialize<NeuronLayerSaveData>(json));
                else
                    throw new InvalidOperationException($"Block type mismatch at index {i}: model has {blocks[i].GetType().Name}, snapshot has {meta.BlockTypes[i]}");
            }
        }

        public static Model LoadFromDirectory(string dir)
        {
            if (!Directory.Exists(dir))
                throw new DirectoryNotFoundException($"Model folder not found: {dir}");

            var meta = JsonSerializer.Deserialize<ModelMeta>(File.ReadAllText(Path.Combine(dir, "meta.json")));
            var blocks = new IBlock[meta.BlockTypes.Length];

            for (int i = 0; i < meta.BlockTypes.Length; i++)
            {
                string blockPath = Path.Combine(dir, $"block_{i}.json");
                if (meta.BlockTypes[i] == "LSTM")
                {
                    var lstm = new LSTM(meta.InputLengths[i], meta.OutputLengths[i]);
                    lstm.LoadFrom(JsonSerializer.Deserialize<LSTMSaveData>(File.ReadAllText(blockPath)));
                    blocks[i] = lstm;
                }
                else if (meta.BlockTypes[i] == "NeuronLayer")
                {
                    var layer = new NeuronLayer(meta.OutputLengths[i], meta.InputLengths[i]);
                    layer.LoadFrom(JsonSerializer.Deserialize<NeuronLayerSaveData>(File.ReadAllText(blockPath)));
                    blocks[i] = layer;
                }
                else
                {
                    throw new NotSupportedException($"Block type {meta.BlockTypes[i]} is not supported for loading");
                }
            }

            return new Model(null, null, blocks);
        }

        public static List<string> ListSavedModels()
        {
            string root = GetModelsRoot();
            if (!Directory.Exists(root)) return new List<string>();
            return Directory.GetDirectories(root).Select(Path.GetFileName).ToList();
        }
    }
}