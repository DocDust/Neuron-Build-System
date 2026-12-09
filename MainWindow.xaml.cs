using MathNet.Numerics.LinearAlgebra;
using NeuronBS;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using MathNet.Numerics;
using System.Windows;

namespace NeuronBS.App
{
    public partial class MainWindow : System.Windows.Window
    {
        private Model model;
        private List<Sample> trainSamples = new();
        private List<Sample> testSamples = new();
        private Dictionary<char, int> charToIdx = new();
        private List<char> idxToChar = new();
        private int vocabSize;
        private int hiddenSize = 128;
        private int seqLen = 250;

        public MainWindow()
        {
            InitializeComponent();
            Logger.SetPath("train_log.txt");

            // Подписываемся на событие логгера
            Logger.OnMessage += (msg) =>
            {
                Dispatcher.BeginInvoke(() =>
                {
                    TbLog.AppendText(msg + Environment.NewLine);
                    TbLog.ScrollToEnd();
                    // Пытаемся обновить статус, если строка не слишком длинная
                    if (msg.Length < 100) TbStatus.Text = msg;
                });
            };
        }

        private void Log(string msg)
        {
            // Теперь просто вызываем Logger, так как он сам обновит UI через событие
            Logger.Info(msg);
        }

        private void BtnLoad_Click(object sender, RoutedEventArgs e)
        {
            var dlg = new Microsoft.Win32.OpenFileDialog { Filter = "Text|*.txt" };
            if (dlg.ShowDialog() != true) return;

            string text = File.ReadAllText(dlg.FileName, Encoding.UTF8);
            PrepareData(text);
            Log($"Текст загружен. Символов: {text.Length}, словарь: {vocabSize}");
        }

        private void PrepareData(string text)
        {
            charToIdx.Clear();
            idxToChar.Clear();
            foreach (char c in text)
            {
                if (!charToIdx.ContainsKey(c))
                {
                    charToIdx[c] = idxToChar.Count;
                    idxToChar.Add(c);
                }
            }
            vocabSize = idxToChar.Count;

            trainSamples.Clear();
            testSamples.Clear();

            int total = text.Length - 1;
            int testStart = (int)(total * 0.9);

            for (int i = 0; i + seqLen < total; i += seqLen)
            {
                var sample = new Sample();
                for (int t = 0; t < seqLen; t++)
                {
                    var x = Vector<double>.Build.Dense(vocabSize);
                    var y = Vector<double>.Build.Dense(vocabSize);
                    x[charToIdx[text[i + t]]] = 1.0;
                    y[charToIdx[text[i + t + 1]]] = 1.0;
                    sample.AddTimestep(x, y);
                }
                if (i < testStart) trainSamples.Add(sample);
                else testSamples.Add(sample);
            }

            var lstm1 = new LSTM(vocabSize, hiddenSize);
            var lstm2 = new LSTM(hiddenSize, hiddenSize);
            var output = new NeuronLayer(vocabSize, hiddenSize);
            model = new Model(null, null, lstm1, lstm2, output);
        }

        private async void BtnTrain_Click(object sender, RoutedEventArgs e)
        {
            if (model == null) { Log("Сначала загрузите текст"); return; }

            int epochs = int.TryParse(TbEpochs.Text, out int ep) ? ep : 5;
            if (epochs < 1) epochs = 1;
            bool earlyStopping = CbEarlyStopping.IsChecked == true;

            BtnTrain.IsEnabled = false;
            BtnStopTrain.IsEnabled = true; // Включаем кнопку остановки

            Log($"Обучение начато. Эпох: {epochs}, early stopping: {earlyStopping}");
            model.ResetAllMemory();

            try
            {
                await Task.Run(() => model.DataFit(trainSamples, testSamples, epochs, earlyStopping));
                Log("Обучение завершено");
            }
            catch (Exception ex)
            {
                Log($"Ошибка обучения: {ex.GetType().Name}: {ex.Message}");
            }
            finally
            {
                BtnTrain.IsEnabled = true;
                BtnStopTrain.IsEnabled = false; // Выключаем кнопку остановки
            }
        }

        private void BtnStopTrain_Click(object sender, RoutedEventArgs e)
        {
            if (model != null)
            {
                model.RequestStop();
                Log("Запрошена остановка. Модель сохранит лучшие веса и завершит работу.");
                BtnStopTrain.IsEnabled = false; // Защита от двойного клика
            }
        }

        private async void BtnGenerate_Click(object sender, RoutedEventArgs e)
        {
            if (model == null) { Log("Нет модели"); return; }
            if (vocabSize == 0) { Log("Сначала загрузите текст или модель"); return; }

            string seed = TbSeed.Text;
            int len = int.TryParse(TbLength.Text, out int l) ? l : 200;
            double temperature = double.TryParse(TbTemperature.Text, out double x) ? x : 200;

            BtnGenerate.IsEnabled = false;
            TbWrite.Clear();
            Log($"Генерация: seed=\"{seed}\", длина={len}");

            try
            {
                await Task.Run(() =>
                {
                    model.ResetAllMemory();
                    var sb = new StringBuilder();
                    Vector<double> lastLogits = null;

                    foreach (char s in seed)
                    {
                        if (!charToIdx.TryGetValue(s, out int idx)) continue;
                        var x = Vector<double>.Build.Dense(vocabSize);
                        x[idx] = 1.0;
                        lastLogits = model.GetOutput(x);
                        sb.Append(s);
                        var snap = sb.ToString();
                        Dispatcher.Invoke(() => TbWrite.Text = snap);
                    }

                    if (lastLogits == null)
                    {
                        var x = Vector<double>.Build.Dense(vocabSize);
                        lastLogits = model.GetOutput(x);
                    }

                    var rng = new Random();
                    for (int step = 0; step < len; step++)
                    {
                        var probs = Softmax(lastLogits, temperature);
                        int nextIdx = SampleFromDistribution(probs, rng);
                        char nextChar = idxToChar[nextIdx];
                        sb.Append(nextChar);
                        var snap = sb.ToString();
                        Dispatcher.Invoke(() => TbWrite.Text = snap);

                        var x = Vector<double>.Build.Dense(vocabSize);
                        x[nextIdx] = 1.0;
                        lastLogits = model.GetOutput(x);
                    }

                    model.ResetAllMemory();
                });
                Log($"Генерация завершена ({len} символов)");
            }
            catch (Exception ex)
            {
                Log($"Ошибка генерации: {ex.GetType().Name}: {ex.Message}");
            }
            finally
            {
                BtnGenerate.IsEnabled = true;
            }
        }

        private static Vector<double> Softmax(Vector<double> logits, double temperature)
        {
            double max = logits.Maximum();
            var exp = logits.Map(z => Math.Exp((z - max) / temperature));
            return exp / exp.Sum();
        }

        private static int SampleFromDistribution(Vector<double> probs, Random rng)
        {
            double r = rng.NextDouble();
            double acc = 0;
            for (int i = 0; i < probs.Count; i++)
            {
                acc += probs[i];
                if (r <= acc) return i;
            }
            return probs.Count - 1;
        }

        private void BtnSave_Click(object sender, RoutedEventArgs e)
        {
            if (model == null) { Log("Нет модели"); return; }
            string name = TbModelName.Text?.Trim();
            if (string.IsNullOrWhiteSpace(name)) { Log("Введите имя модели"); return; }

            try
            {
                model.Save(name);
                string dir = Path.Combine(Model.GetModelsRoot(), name);
                var vocab = new VocabularySaveData
                {
                    Chars = idxToChar.Select(c => c.ToString()).ToArray()
                };
                File.WriteAllText(Path.Combine(dir, "vocab.json"),
                    JsonSerializer.Serialize(vocab, new JsonSerializerOptions { WriteIndented = true }));
                Log($"Модель сохранена: {dir}");
            }
            catch (Exception ex)
            {
                Log($"Ошибка сохранения: {ex.GetType().Name}: {ex.Message}");
            }
        }

        private void BtnLoadModel_Click(object sender, RoutedEventArgs e)
        {
            string name = TbModelName.Text?.Trim();
            if (string.IsNullOrWhiteSpace(name)) { Log("Введите имя модели"); return; }

            string dir = Path.Combine(Model.GetModelsRoot(), name);
            if (!Directory.Exists(dir))
            {
                var existing = Model.ListSavedModels();
                Log($"Модель '{name}' не найдена в {Model.GetModelsRoot()}. Доступные: {(existing.Count == 0 ? "(нет)" : string.Join(", ", existing))}");
                return;
            }

            try
            {
                string vocabPath = Path.Combine(dir, "vocab.json");
                if (!File.Exists(vocabPath))
                {
                    Log("В папке модели нет vocab.json — невозможно восстановить словарь");
                    return;
                }
                var vocab = JsonSerializer.Deserialize<VocabularySaveData>(File.ReadAllText(vocabPath));
                idxToChar = vocab.Chars.Select(s => s[0]).ToList();
                charToIdx.Clear();
                for (int i = 0; i < idxToChar.Count; i++)
                    charToIdx[idxToChar[i]] = i;
                vocabSize = idxToChar.Count;

                model = Model.Load(name);
                Log($"Модель загружена: {name} (словарь: {vocabSize})");
            }
            catch (Exception ex)
            {
                Log($"Ошибка загрузки: {ex.GetType().Name}: {ex.Message}");
            }
        }

        private void BtnListModels_Click(object sender, RoutedEventArgs e)
        {
            var list = Model.ListSavedModels();
            Log($"Сохранённые модели в {Model.GetModelsRoot()}:");
            if (list.Count == 0) Log("  (нет)");
            else foreach (var m in list) Log($"  - {m}");
        }

        private void BtnTest_Click(object sender, RoutedEventArgs e)
        {
            Log("Тест пока не реализован в этой версии");
        }
    }
}