using System;
using System.IO;

namespace NeuronBS
{
    public static class Logger
    {
        private static readonly object _lock = new object();
        private static string _path = "train_log.txt";
        public static event Action<string>? OnMessage;

        public static void SetPath(string path) => _path = path;

        public static void Info(string message)
        {
            string line = $"[{DateTime.Now:HH:mm:ss}] {message}";

            OnMessage?.Invoke(line);

            lock (_lock)
            {
                try
                {
                    File.AppendAllText(_path, line + Environment.NewLine);
                }
                catch { }
            }
        }
    }
}