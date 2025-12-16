from copy import deepcopy
import math
import sys
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import sys
from io import StringIO
import random
from typing import List
import re
from datetime import datetime

EPS = 1e-10

# === Функции для парсинга выражений ===
def remove_spaces(s: str) -> str:
    return ''.join(ch for ch in s if not ch.isspace())

def parse_expression(expr: str):
    """
    Парсит выражение вида "max 2x1 + 3x2" или "2x1-4x3" и возвращает:
      coeffs: dict {var_index (1-based): coefficient}
      max_var_index: максимальный найденный индекс переменной (int)
    """
    s = remove_spaces(expr)
    if s.lower().startswith("max"):
        s = s[3:]
    elif s.lower().startswith("min"):
        s = s[3:]

    if not s:
        return {}, 0

    if s[0] not in "+-":
        s = "+" + s

    coeffs = {}
    max_idx = 0
    term = ""
    sign = 1.0
    i = 0
    while i <= len(s):
        if i == len(s) or s[i] in "+-":
            if term:
                t = term.replace('*', '')
                xpos = t.find('x')
                if xpos != -1:
                    coeff_part = t[:xpos]
                    if coeff_part == "" or coeff_part == "+" or coeff_part == "-":
                        coeff_value = 1.0
                    else:
                        try:
                            coeff_value = float(coeff_part)
                        except:
                            coeff_value = 1.0
                    var_part = t[xpos + 1:]
                    try:
                        var_idx = int(var_part) if var_part != "" else 1
                    except:
                        var_idx = 1
                    coeffs[var_idx] = coeffs.get(var_idx, 0.0) + sign * coeff_value
                    if var_idx > max_idx:
                        max_idx = var_idx
            term = ""
            if i < len(s):
                sign = 1.0 if s[i] == '+' else -1.0
        else:
            term += s[i]
        i += 1

    return coeffs, max_idx

# === Вспомогательные функции для проверки оптимальности ===
def parse_plan(plan_text: str, num_vars: int):
    """Парсит план вида '0,1,0,2' в список чисел"""
    plan_text = plan_text.strip().lower()
    plan_text = re.sub(r'[^0-9,.\-]', '', plan_text)
    parts = [p.strip() for p in plan_text.split(',') if p.strip() != ""]
    
    try:
        if len(parts) != num_vars:
            raise ValueError(f"План должен содержать {num_vars} чисел, получено {len(parts)}")
        
        plan = [float(p.replace(",", ".").strip()) for p in parts]
        return plan
    except Exception as e:
        raise ValueError(f"Неверный формат плана: {e}")

def fmt(x):
    """Форматирование числа для вывода"""
    if abs(x) < EPS:
        return "0"
    if abs(x - round(x)) < EPS:
        return str(int(round(x)))
    return f"{x:.4f}".rstrip('0').rstrip('.')

def check_plan_feasibility(plan, A, b, signs):
    """Проверка допустимости плана"""
    violations = []
    is_feasible = True
    
    for i in range(len(A)):
        lhs = sum(A[i][j] * plan[j] for j in range(len(plan)))
        
        if signs[i] == "<=" and lhs > b[i] + EPS:
            is_feasible = False
            violations.append(f"Ограничение {i+1}: {fmt(lhs)} > {fmt(b[i])}")
        elif signs[i] == ">=" and lhs < b[i] - EPS:
            is_feasible = False
            violations.append(f"Ограничение {i+1}: {fmt(lhs)} < {fmt(b[i])}")
        elif signs[i] == "=" and abs(lhs - b[i]) > EPS:
            is_feasible = False
            violations.append(f"Ограничение {i+1}: {fmt(lhs)} ≠ {fmt(b[i])}")
    
    return is_feasible, violations

def compute_plan_objective(plan, c):
    """Вычисление значения целевой функции для плана"""
    return sum(c[i] * plan[i] for i in range(len(plan)))

def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))

def normalize_constraints_to_leq(A, b, signs):
    """Приводит ограничения к виду A x <= b.
    Поддерживает только '<=' и '>=' (знак '>=' домножается на -1).
    Равенства '=' для данного алгоритма не поддерживаются (т.к. меняют вид двойственной задачи).
    """
    A2, b2 = [], []
    for row, rhs, sgn in zip(A, b, signs):
        if sgn == "<=":
            A2.append(row[:])
            b2.append(rhs)
        elif sgn == ">=":
            A2.append([-v for v in row])
            b2.append(-rhs)
        else:
            raise ValueError("Алгоритм проверки плана на оптимальность поддерживает только ограничения вида <= или >= (равенства '=' не поддерживаются).")
    return A2, b2

def gauss_solve_unique(M, d, n_vars, eps=1e-10):
    """Решает систему линейных уравнений M y = d методом Гаусса (RREF) и определяет тип решения.
    Возвращает:
      ('none', None, rank)      - решений нет
      ('infinite', None, rank)  - решений бесконечно много (rank < n_vars)
      ('unique', y, rank)       - единственное решение
    """
    if not M:
        # 0 уравнений
        if n_vars == 0:
            return "unique", [], 0
        return "infinite", None, 0

    # строим расширенную матрицу
    A = [row[:] + [rhs] for row, rhs in zip(M, d)]
    m = len(A)
    n = n_vars

    pivot_row = 0
    pivot_cols = []

    for col in range(n):
        # ищем опорную строку
        sel = None
        for r in range(pivot_row, m):
            if abs(A[r][col]) > eps:
                sel = r
                break
        if sel is None:
            continue

        A[pivot_row], A[sel] = A[sel], A[pivot_row]

        # нормируем опорный элемент
        pv = A[pivot_row][col]
        for j in range(col, n+1):
            A[pivot_row][j] /= pv

        # зануляем столбец во всех остальных строках
        for r in range(m):
            if r == pivot_row:
                continue
            factor = A[r][col]
            if abs(factor) <= eps:
                continue
            for j in range(col, n+1):
                A[r][j] -= factor * A[pivot_row][j]

        pivot_cols.append(col)
        pivot_row += 1
        if pivot_row == m:
            break

    rank = len(pivot_cols)

    # проверка на несовместность: 0...0 | nonzero
    for r in range(m):
        all_zero = True
        for c in range(n):
            if abs(A[r][c]) > eps:
                all_zero = False
                break
        if all_zero and abs(A[r][n]) > eps:
            return "none", None, rank

    if rank < n:
        return "infinite", None, rank

    # единственное решение (матрица приведена к RREF)
    y = [0.0] * n
    for r, c in enumerate(pivot_cols):
        y[c] = A[r][n]
    return "unique", y, rank


# === Классы для транспортной задачи ===
class TransportData:
    def __init__(self, a: List[int], b: List[int], c: List[List[int]]):
        self.a = a.copy()
        self.b = b.copy()
        self.c = [row.copy() for row in c]
        self.balanced = False
        self.balance_diff = 0
        self.check_balance()
    
    def check_balance(self) -> bool:
        total_a = sum(self.a)
        total_b = sum(self.b)
        self.balance_diff = total_b - total_a
        self.balanced = (total_a == total_b)
        return self.balanced
    
    def auto_balance(self):
        if self.balanced:
            return
        
        if self.balance_diff > 0:
            self.a.append(self.balance_diff)
            new_row = [0] * len(self.b)
            self.c.append(new_row)
        else:
            self.b.append(-self.balance_diff)
            for i in range(len(self.c)):
                self.c[i].append(0)
        self.balanced = True

class TransportPlan:
    def __init__(self, data: TransportData):
        self.data = data
        self.used_fictitious_supplier = False
        self.used_fictitious_consumer = False
        self.log = []
        
        data.auto_balance()
        
        n = len(data.a)
        m = len(data.b)
        self.x = [[0] * m for _ in range(n)]
        
        if data.balance_diff > 0:
            self.used_fictitious_supplier = True
            self.log.append(f"Добавлен фиктивный поставщик с запасом {data.balance_diff}")
        if data.balance_diff < 0:
            self.used_fictitious_consumer = True
            self.log.append(f"Добавлен фиктивный потребитель с потребностью {-data.balance_diff}")
        
        self.log.append(f"Задача сбалансирована. Поставщиков: {n}, Потребителей: {m}")
    
    def northwest(self):
        self.log.append("\n=== Метод северо-западного угла ===")
        a = self.data.a.copy()
        b = self.data.b.copy()
        
        i, j = 0, 0
        step = 1
        while i < len(a) and j < len(b):
            val = min(a[i], b[j])
            self.x[i][j] = val
            
            self.log.append(f"Шаг {step}: Поставщик A{i+1}, Потребитель B{j+1}")
            self.log.append(f"  Запас: {a[i]}, Потребность: {b[j]}")
            self.log.append(f"  Выделено: {val} единиц (стоимость: {self.data.c[i][j]} за ед.)")
            
            a[i] -= val
            b[j] -= val
            
            if a[i] == 0:
                self.log.append(f"  Запас поставщика A{i+1} исчерпан")
                i += 1
            if b[j] == 0:
                self.log.append(f"  Потребность потребителя B{j+1} удовлетворена")
                j += 1
            step += 1
        
        self.log.append(f"Итоговая стоимость: {self.cost()}")
    
    def minimal_cost(self):
        self.log.append("\n=== Метод минимальной стоимости ===")
        a = self.data.a.copy()
        b = self.data.b.copy()
        
        cells = []
        for i in range(len(self.data.a)):
            for j in range(len(self.data.b)):
                cells.append((self.data.c[i][j], i, j))
        
        cells.sort(key=lambda x: x[0])
        
        step = 1
        for cost_val, i, j in cells:
            if a[i] > 0 and b[j] > 0:
                val = min(a[i], b[j])
                self.x[i][j] = val
                
                self.log.append(f"Шаг {step}: Поставщик A{i+1}, Потребитель B{j+1}")
                self.log.append(f"  Стоимость: {cost_val}, Запас: {a[i]}, Потребность: {b[j]}")
                self.log.append(f"  Выделено: {val} единиц")
                
                a[i] -= val
                b[j] -= val
                step += 1
        
        self.log.append(f"Итоговая стоимость: {self.cost()}")
    
    def simple_improvement(self):
        self.log.append("\n=== Улучшение плана ===")
        n = len(self.data.a)
        m = len(self.data.b)
        
        improvement_found = False
        for attempt in range(100):
            i1 = random.randint(0, n-1)
            i2 = (i1 + 1 + random.randint(0, n-2)) % n if n > 1 else i1
            j1 = random.randint(0, m-1)
            j2 = (j1 + 1 + random.randint(0, m-2)) % m if m > 1 else j1
            
            if i1 == i2 or j1 == j2:
                continue
            
            if (self.x[i1][j1] > 0 and self.x[i2][j2] > 0 and
                self.x[i1][j2] == 0 and self.x[i2][j1] == 0):
                
                current_cost = self.data.c[i1][j1] + self.data.c[i2][j2]
                new_cost = self.data.c[i1][j2] + self.data.c[i2][j1]
                
                self.log.append(f"Проверяем цикл: ({i1+1},{j1+1}) ↔ ({i2+1},{j2+1})")
                self.log.append(f"  Текущая стоимость: {current_cost}, Новая стоимость: {new_cost}")
                
                if new_cost < current_cost:
                    transfer = min(self.x[i1][j1], self.x[i2][j2])
                    backup = [row.copy() for row in self.x]
                    
                    self.x[i1][j1] -= transfer
                    self.x[i2][j2] -= transfer
                    self.x[i1][j2] += transfer
                    self.x[i2][j1] += transfer
                    
                    if not self.is_valid():
                        self.x = backup
                        self.log.append(f"  ❌ Перераспределение {transfer} ед. нарушает ограничения - отмена")
                    else:
                        self.log.append(f"  ✅ Улучшение найдено! Перераспределяем {transfer} ед.")
                        self.log.append(f"  Экономия: {(current_cost - new_cost) * transfer}")
                        improvement_found = True
        
        if not improvement_found:
            self.log.append("Улучшений не найдено")
    
    def full_optimize(self):
        self.log.append("\n" + "="*50)
        self.log.append("ПОЛНАЯ ОПТИМИЗАЦИЯ")
        self.log.append("="*50)
        
        best_plan = [row.copy() for row in self.x]
        best_cost = self.cost()
        
        for method in range(2):
            n = len(self.x)
            m = len(self.x[0]) if n > 0 else 0
            self.x = [[0] * m for _ in range(n)]
            
            self.log.append(f"\n--- Метод {'С-З угол' if method == 0 else 'Мин. стоимость'} ---")
            
            if method == 0:
                self.northwest()
            else:
                self.minimal_cost()
            
            self.simple_improvement()
            
            current_cost = self.cost()
            self.log.append(f"Стоимость после улучшения: {current_cost}")
            
            if current_cost < best_cost and self.is_valid():
                best_cost = current_cost
                best_plan = [row.copy() for row in self.x]
        
        self.x = best_plan
        self.log.append(f"\nЛучшая стоимость: {best_cost}")
    
    def cost(self) -> int:
        total = 0
        for i in range(len(self.x)):
            for j in range(len(self.x[i])):
                total += self.x[i][j] * self.data.c[i][j]
        return total
    
    def is_valid(self) -> bool:
        n = len(self.data.a)
        m = len(self.data.b)
        
        for i in range(n):
            row_sum = sum(self.x[i])
            if row_sum != self.data.a[i]:
                return False
        
        for j in range(m):
            col_sum = sum(self.x[i][j] for i in range(n))
            if col_sum != self.data.b[j]:
                return False
        
        return True

class TransportGUI:
    def __init__(self, parent_frame):
        """Инициализация внутри фрейма"""
        self.root = parent_frame
        
        self.suppliers_var = tk.StringVar(value="3")
        self.consumers_var = tk.StringVar(value="4")
        self.current_method = None
        self.current_cost = 0
        self.log_history = []
        
        # Создаем виджеты внутри переданного фрейма
        self.setup_ui_in_frame()
    
    def setup_ui_in_frame(self):
        """Настройка интерфейса внутри фрейма - ВСЕ ТАБЛИЦЫ ВИДНЫ СРАЗУ"""
        # Главный контейнер с вертикальным и горизонтальным разделением
        main_paned = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Верхняя часть - таблицы данных
        tables_frame = ttk.Frame(main_paned)
        main_paned.add(tables_frame, weight=2)
        
        # Нижняя часть - логи
        log_frame = ttk.LabelFrame(main_paned, text="Логи решения", padding=5)
        main_paned.add(log_frame, weight=1)
        
        # ========== ВЕРХНЯЯ ЧАСТЬ: ТАБЛИЦЫ ==========
        # Панель управления сверху
        control_frame = tk.LabelFrame(tables_frame, text="Управление", padx=10, pady=10)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        tk.Label(control_frame, text="Поставщиков:", font=('Arial', 10)).grid(row=0, column=0, padx=5, sticky='w')
        tk.Entry(control_frame, textvariable=self.suppliers_var, width=10, font=('Arial', 10)).grid(row=0, column=1, padx=5)
        
        tk.Label(control_frame, text="Потребителей:", font=('Arial', 10)).grid(row=0, column=2, padx=5, sticky='w')
        tk.Entry(control_frame, textvariable=self.consumers_var, width=10, font=('Arial', 10)).grid(row=0, column=3, padx=5)
        
        buttons = [
            ("Создать таблицы", self.create_tables, "lightgreen", 16),
            ("С-З угол", self.northwest_method, "lightblue", 14),
            ("Мин. стоимость", self.minimal_cost_method, "lightblue", 14),
            ("Оптимизировать", self.optimize_method, "yellow", 14),
            ("Сохранить логи", self.save_logs, "lightcoral", 14)
        ]
        
        for i, (text, command, color, width) in enumerate(buttons):
            btn = tk.Button(control_frame, text=text, command=command, 
                           bg=color, width=width, font=('Arial', 9, 'bold'))
            btn.grid(row=0, column=4+i, padx=5, ipady=3)
        
        # Панель для трех таблиц
        tables_paned = ttk.PanedWindow(tables_frame, orient=tk.HORIZONTAL)
        tables_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Таблица 1: Запасы и потребности
        supply_frame = tk.LabelFrame(tables_paned, text="Запасы и потребности", font=('Arial', 11, 'bold'))
        tables_paned.add(supply_frame, weight=1)
        
        # Создаем Treeview с прокруткой
        supply_scroll_y = ttk.Scrollbar(supply_frame)
        supply_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.supply_tree = ttk.Treeview(supply_frame, height=8, selectmode="browse",
                                       yscrollcommand=supply_scroll_y.set)
        self.supply_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        supply_scroll_y.config(command=self.supply_tree.yview)
        
        # Таблица 2: Стоимости перевозок
        cost_frame = tk.LabelFrame(tables_paned, text="Стоимости перевозок", font=('Arial', 11, 'bold'))
        tables_paned.add(cost_frame, weight=1)
        
        # Прокрутка для таблицы стоимостей
        cost_scroll_y = ttk.Scrollbar(cost_frame)
        cost_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        
        cost_scroll_x = ttk.Scrollbar(cost_frame, orient=tk.HORIZONTAL)
        cost_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.cost_tree = ttk.Treeview(cost_frame, height=8,
                                     yscrollcommand=cost_scroll_y.set,
                                     xscrollcommand=cost_scroll_x.set)
        self.cost_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        cost_scroll_y.config(command=self.cost_tree.yview)
        cost_scroll_x.config(command=self.cost_tree.xview)
        
        # Таблица 3: Оптимальный план
        result_frame = tk.LabelFrame(tables_paned, text="Оптимальный план", font=('Arial', 11, 'bold'))
        tables_paned.add(result_frame, weight=1)
        
        # Прокрутка для результирующей таблицы
        result_scroll_y = ttk.Scrollbar(result_frame)
        result_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        
        result_scroll_x = ttk.Scrollbar(result_frame, orient=tk.HORIZONTAL)
        result_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.result_tree = ttk.Treeview(result_frame, height=8,
                                       yscrollcommand=result_scroll_y.set,
                                       xscrollcommand=result_scroll_x.set)
        self.result_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        result_scroll_y.config(command=self.result_tree.yview)
        result_scroll_x.config(command=self.result_tree.xview)
        
        # ========== НИЖНЯЯ ЧАСТЬ: ЛОГИ ==========
        self.log_text = scrolledtext.ScrolledText(log_frame, height=10, wrap=tk.WORD,
                                                 font=('Consolas', 9))
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Кнопки управления логами
        log_buttons = tk.Frame(log_frame)
        log_buttons.pack(fill=tk.X, padx=5, pady=(0, 5))
        
        tk.Button(log_buttons, text="Очистить логи", command=self.clear_logs,
                 bg="lightgray", font=('Arial', 9)).pack(side=tk.LEFT, padx=2)
        tk.Button(log_buttons, text="Копировать логи", command=self.copy_logs,
                 bg="lightblue", font=('Arial', 9)).pack(side=tk.LEFT, padx=2)
        
        # Привязка двойного клика для редактирования
        self.supply_tree.bind("<Double-Button-1>", lambda e: self.edit_cell_dialog(self.supply_tree))
        self.cost_tree.bind("<Double-Button-1>", lambda e: self.edit_cell_dialog(self.cost_tree))
        
        # Добавляем пример данных
        self.add_sample_data()
    
    def add_sample_data(self):
        """Добавление примерных данных для демонстрации"""
        try:
            suppliers = 3
            consumers = 4
            
            self.suppliers_var.set(str(suppliers))
            self.consumers_var.set(str(consumers))
            
            self.create_supply_table(suppliers, consumers)
            self.create_cost_table(suppliers, consumers)
            self.create_result_table(suppliers, consumers)
            
            # Заполняем примерные данные
            supply_data = [
                ("A1", "100", "B1", "40"),
                ("A2", "120", "B2", "60"),
                ("A3", "80", "B3", "90"),
                ("", "", "B4", "50")
            ]
            
            for i, data in enumerate(supply_data):
                if i < len(self.supply_tree.get_children()):
                    self.supply_tree.item(self.supply_tree.get_children()[i], values=data)
            
            cost_data = [
                ["5", "8", "3", "6"],
                ["4", "2", "7", "5"],
                ["6", "4", "3", "7"]
            ]
            
            for i, row in enumerate(cost_data):
                if i < len(self.cost_tree.get_children()):
                    self.cost_tree.item(self.cost_tree.get_children()[i], values=row)
            
            self.add_log("Загружены демонстрационные данные.")
            self.add_log("Дважды кликните на ячейку для редактирования.")
            self.add_log("Для начала решения нажмите 'С-З угол' или 'Мин. стоимость'.")
            
        except Exception as e:
            self.add_log(f"Ошибка загрузки демо-данных: {str(e)}")
    
    def add_log(self, message):
        """Добавление сообщения в логи"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.log_history.append(log_entry)
        self.log_text.insert(tk.END, log_entry + "\n")
        self.log_text.see(tk.END)
    
    def clear_logs(self):
        """Очистка логов"""
        self.log_text.delete(1.0, tk.END)
        self.log_history = []
        self.add_log("Логи очищены")
    
    def copy_logs(self):
        """Копирование логов в буфер обмена"""
        text = self.log_text.get(1.0, tk.END)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.add_log("Логи скопированы в буфер обмена")
    
    def save_logs(self):
        """Сохранение логов в файл"""
        if not self.log_history:
            messagebox.showwarning("Предупреждение", "Нет данных для сохранения!")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Текстовые файлы", "*.txt"), ("Все файлы", "*.*")],
            title="Сохранить логи транспортной задачи",
            initialfile=f"transport_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("=" * 60 + "\n")
                    f.write("ЛОГИ РЕШЕНИЯ ТРАНСПОРТНОЙ ЗАДАЧИ\n")
                    f.write(f"Время создания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("=" * 60 + "\n\n")
                    
                    # Записываем входные данные
                    f.write("ВХОДНЫЕ ДАННЫЕ:\n")
                    f.write("-" * 40 + "\n")
                    
                    # Запасы
                    f.write("Запасы поставщиков:\n")
                    for i, item_id in enumerate(self.supply_tree.get_children()):
                        values = self.supply_tree.item(item_id)["values"]
                        if values and len(values) > 1:
                            f.write(f"  {values[0]}: {values[1]}\n")
                    
                    # Потребности
                    f.write("\nПотребности потребителей:\n")
                    for i, item_id in enumerate(self.supply_tree.get_children()):
                        values = self.supply_tree.item(item_id)["values"]
                        if values and len(values) > 3:
                            f.write(f"  {values[2]}: {values[3]}\n")
                    
                    # Стоимости
                    f.write("\nМатрица стоимостей:\n")
                    columns = self.cost_tree["columns"]
                    f.write("     " + "  ".join(columns) + "\n")
                    
                    for i, item_id in enumerate(self.cost_tree.get_children()):
                        values = self.cost_tree.item(item_id)["values"]
                        supplier_name = f"A{i+1}"
                        f.write(f"{supplier_name:3} " + "  ".join(f"{v:>3}" for v in values) + "\n")
                    
                    f.write("\n" + "=" * 60 + "\n")
                    f.write("ПРОЦЕСС РЕШЕНИЯ:\n")
                    f.write("=" * 60 + "\n\n")
                    
                    for log_entry in self.log_history:
                        f.write(log_entry + "\n")
                
                self.add_log(f"Логи сохранены в файл: {file_path}")
                messagebox.showinfo("Успех", f"Логи сохранены в файл:\n{file_path}")
                
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить файл:\n{str(e)}")
    
    def edit_cell_dialog(self, treeview):
        selected = treeview.selection()
        if not selected:
            return
        
        item = selected[0]
        column = treeview.identify_column(self.root.winfo_pointerx() - treeview.winfo_rootx())
        
        if column == "#0":  # Заголовок строки
            return
        
        try:
            column_index = int(column[1:]) - 1
        except:
            return
        
        values = treeview.item(item, "values")
        if column_index >= len(values):
            return
        
        current_value = values[column_index]
        
        # Создаем диалоговое окно
        dialog = tk.Toplevel(self.root)
        dialog.title("Редактирование")
        dialog.geometry("300x150")
        dialog.transient(self.root)
        dialog.grab_set()
        
        tk.Label(dialog, text="Введите новое значение:").pack(pady=10)
        
        value_var = tk.StringVar(value=current_value)
        entry = tk.Entry(dialog, textvariable=value_var, font=('Arial', 12))
        entry.pack(pady=5, padx=20, fill=tk.X)
        entry.select_range(0, tk.END)
        entry.focus_set()
        
        def save_and_close():
            new_value = value_var.get()
            try:
                float_val = float(new_value)
                if float_val < 0:
                    messagebox.showerror("Ошибка", "Значение должно быть неотрицательным!", parent=dialog)
                    return
                    
                values_list = list(values)
                values_list[column_index] = new_value
                treeview.item(item, values=values_list)
                
                # Логируем изменение
                self.add_log(f"Изменена ячейка: строка {treeview.index(item)+1}, колонка {column_index+1}: {current_value} → {new_value}")
                
                dialog.destroy()
            except ValueError:
                messagebox.showerror("Ошибка", "Введите числовое значение!", parent=dialog)
        
        tk.Button(dialog, text="Сохранить", command=save_and_close, bg="lightgreen").pack(pady=10)
        dialog.bind("<Return>", lambda e: save_and_close())
        dialog.bind("<Escape>", lambda e: dialog.destroy())
    
    def create_tables(self):
        try:
            suppliers = int(self.suppliers_var.get())
            consumers = int(self.consumers_var.get())
            
            if suppliers <= 0 or consumers <= 0:
                messagebox.showerror("Ошибка", "Количество должно быть больше 0!")
                return
            
            self.add_log(f"Созданы таблицы: {suppliers} поставщиков, {consumers} потребителей")
            self.create_supply_table(suppliers, consumers)
            self.create_cost_table(suppliers, consumers)
            self.create_result_table(suppliers, consumers)
            
        except ValueError as e:
            messagebox.showerror("Ошибка", "Введите корректные числа!")
    
    def create_supply_table(self, suppliers, consumers):
        self.supply_tree.delete(*self.supply_tree.get_children())
        
        self.supply_tree["columns"] = ("supplier", "supply", "consumer", "demand")
        self.supply_tree.column("#0", width=0, stretch=tk.NO)
        self.supply_tree.column("supplier", width=80, minwidth=80, stretch=tk.NO)
        self.supply_tree.column("supply", width=60, minwidth=60, stretch=tk.NO)
        self.supply_tree.column("consumer", width=80, minwidth=80, stretch=tk.NO)
        self.supply_tree.column("demand", width=60, minwidth=60, stretch=tk.NO)
        
        self.supply_tree.heading("supplier", text="Поставщик")
        self.supply_tree.heading("supply", text="Запас")
        self.supply_tree.heading("consumer", text="Потребитель")
        self.supply_tree.heading("demand", text="Потребность")
        
        max_rows = max(suppliers, consumers)
        for i in range(max_rows):
            supplier_val = f"A{i+1}" if i < suppliers else ""
            consumer_val = f"B{i+1}" if i < consumers else ""
            self.supply_tree.insert("", "end", values=(supplier_val, "0", consumer_val, "0"))
    
    def create_cost_table(self, suppliers, consumers):
        self.cost_tree.delete(*self.cost_tree.get_children())
        
        columns = [f"B{j+1}" for j in range(consumers)]
        self.cost_tree["columns"] = columns
        self.cost_tree["show"] = "headings"
        
        for col in columns:
            self.cost_tree.heading(col, text=col, anchor='center')
            self.cost_tree.column(col, width=50, minwidth=50, anchor='center')
        
        for i in range(suppliers):
            values = ["0"] * consumers
            self.cost_tree.insert("", "end", values=values, tags=(f"row_{i}",))
        
        # Альтернативная цветовая схема для строк
        for i in range(suppliers):
            if i % 2 == 0:
                self.cost_tree.tag_configure(f"row_{i}", background='#f0f0f0')
    
    def create_result_table(self, suppliers, consumers):
        self.result_tree.delete(*self.result_tree.get_children())
        
        columns = [f"B{j+1}" for j in range(consumers)]
        self.result_tree["columns"] = columns
        self.result_tree["show"] = "headings"
        
        for col in columns:
            self.result_tree.heading(col, text=col, anchor='center')
            self.result_tree.column(col, width=50, minwidth=50, anchor='center')
        
        for i in range(suppliers):
            values = ["0"] * consumers
            self.result_tree.insert("", "end", values=values, tags=(f"result_row_{i}",))
        
        # Цветовая схема для результирующей таблицы
        for i in range(suppliers):
            if i % 2 == 0:
                self.result_tree.tag_configure(f"result_row_{i}", background='#e8f4ff')
    
    def northwest_method(self):
        try:
            self.add_log("="*60)
            self.add_log("НАЧАЛО РЕШЕНИЯ: МЕТОД СЕВЕРО-ЗАПАДНОГО УГЛА")
            self.add_log("="*60)
            
            data = self.read_transport_data()
            
            # Логируем входные данные
            self.add_log(f"Входные данные:")
            self.add_log(f"  Запасы: {data.a}")
            self.add_log(f"  Потребности: {data.b}")
            self.add_log(f"  Общий запас: {sum(data.a)}")
            self.add_log(f"  Общая потребность: {sum(data.b)}")
            
            if not data.balanced:
                self.add_log(f"  Задача несбалансирована. Разница: {data.balance_diff}")
            
            plan = TransportPlan(data)
            plan.northwest()
            
            # Добавляем логи из плана
            for log_entry in plan.log:
                self.add_log(log_entry)
            
            self.display_plan(plan)
            
            self.current_method = "northwest"
            self.current_cost = plan.cost()
            
            self.add_log(f"\nИтоги:")
            self.add_log(f"  Метод: северо-западный угол")
            self.add_log(f"  Общая стоимость: {plan.cost()}")
            self.add_log(f"  План корректен: {'Да' if plan.is_valid() else 'Нет'}")
            self.add_log("="*60)
            
        except Exception as e:
            self.add_log(f"❌ ОШИБКА: {str(e)}")
            messagebox.showerror("Ошибка", f"Ошибка: {str(e)}")
    
    def minimal_cost_method(self):
        try:
            self.add_log("="*60)
            self.add_log("НАЧАЛО РЕШЕНИЯ: МЕТОД МИНИМАЛЬНОЙ СТОИМОСТИ")
            self.add_log("="*60)
            
            data = self.read_transport_data()
            
            # Логируем входные данные
            self.add_log(f"Входные данные:")
            self.add_log(f"  Запасы: {data.a}")
            self.add_log(f"  Потребности: {data.b}")
            self.add_log(f"  Матрица стоимостей:")
            for i, row in enumerate(data.c):
                self.add_log(f"    A{i+1}: {row}")
            
            plan = TransportPlan(data)
            plan.minimal_cost()
            
            # Добавляем логи из плана
            for log_entry in plan.log:
                self.add_log(log_entry)
            
            self.display_plan(plan)
            
            self.current_method = "minimal"
            self.current_cost = plan.cost()
            
            self.add_log(f"\nИтоги:")
            self.add_log(f"  Метод: минимальная стоимость")
            self.add_log(f"  Общая стоимость: {plan.cost()}")
            self.add_log(f"  План корректен: {'Да' if plan.is_valid() else 'Нет'}")
            self.add_log("="*60)
            
        except Exception as e:
            self.add_log(f"❌ ОШИБКА: {str(e)}")
            messagebox.showerror("Ошибка", f"Ошибка: {str(e)}")
    
    def optimize_method(self):
        try:
            if not self.current_method:
                messagebox.showwarning("Предупреждение", 
                    "Сначала используйте один из методов (С-З угол или Мин. стоимость)")
                return
            
            self.add_log("="*60)
            self.add_log("НАЧАЛО ОПТИМИЗАЦИИ ПЛАНА")
            self.add_log("="*60)
            
            data = self.read_transport_data()
            plan = TransportPlan(data)
            
            if self.current_method == "northwest":
                self.add_log(f"Начальный метод: северо-западный угол")
                plan.northwest()
            elif self.current_method == "minimal":
                self.add_log(f"Начальный метод: минимальная стоимость")
                plan.minimal_cost()
            
            initial_cost = plan.cost()
            self.add_log(f"Начальная стоимость: {initial_cost}")
            
            plan.full_optimize()
            final_cost = plan.cost()
            
            # Добавляем логи из плана
            for log_entry in plan.log:
                self.add_log(log_entry)
            
            self.display_plan(plan)
            
            self.add_log(f"\nИТОГИ ОПТИМИЗАЦИИ:")
            self.add_log(f"  Начальная стоимость: {initial_cost}")
            self.add_log(f"  Конечная стоимость: {final_cost}")
            self.add_log(f"  Экономия: {initial_cost - final_cost}")
            self.add_log(f"  Процент улучшения: {((initial_cost - final_cost) / initial_cost * 100):.2f}%")
            self.add_log(f"  План корректен: {'Да' if plan.is_valid() else 'Нет'}")
            self.add_log("="*60)
            
        except Exception as e:
            self.add_log(f"❌ ОШИБКА: {str(e)}")
            messagebox.showerror("Ошибка", f"Ошибка: {str(e)}")
    
    def read_transport_data(self) -> TransportData:
        suppliers = int(self.suppliers_var.get())
        consumers = int(self.consumers_var.get())
        
        a = [0] * suppliers
        b = [0] * consumers
        c = [[0] * consumers for _ in range(suppliers)]
        
        # Читаем запасы
        for i in range(suppliers):
            if i < len(self.supply_tree.get_children()):
                item = self.supply_tree.get_children()[i]
                values = self.supply_tree.item(item)["values"]
                if values and len(values) > 1:
                    try:
                        a[i] = int(float(values[1])) if values[1] else 0
                    except:
                        a[i] = 0
        
        # Читаем потребности
        for j in range(consumers):
            item_index = j if j < len(self.supply_tree.get_children()) else len(self.supply_tree.get_children()) - 1
            if item_index >= 0:
                item = self.supply_tree.get_children()[item_index]
                values = self.supply_tree.item(item)["values"]
                if values and len(values) > 3:
                    try:
                        b[j] = int(float(values[3])) if values[3] else 0
                    except:
                        b[j] = 0
        
        # Читаем стоимости
        for i in range(suppliers):
            if i < len(self.cost_tree.get_children()):
                item = self.cost_tree.get_children()[i]
                values = self.cost_tree.item(item)["values"]
                for j in range(consumers):
                    if values and j < len(values):
                        try:
                            c[i][j] = int(float(values[j])) if values[j] else 0
                        except:
                            c[i][j] = 0
        
        return TransportData(a, b, c)
    
    def display_plan(self, plan: TransportPlan):
        self.result_tree.delete(*self.result_tree.get_children())
        
        suppliers = len(plan.data.a)
        consumers = len(plan.data.b)
        
        columns = []
        for j in range(consumers):
            name = f"B{j+1}"
            if plan.used_fictitious_consumer and j == consumers - 1:
                name = "Bф"
            columns.append(name)
        
        self.result_tree["columns"] = columns
        for col in columns:
            self.result_tree.heading(col, text=col, anchor='center')
        
        for i in range(suppliers):
            row_values = []
            row_sum = 0
            for j in range(consumers):
                val = plan.x[i][j]
                row_values.append(str(val))
                row_sum += val
            
            # Подсвечиваем ненулевые ячейки
            tags = (f"result_row_{i}",)
            if row_sum > 0:
                tags = tags + ("non_zero_row",)
            
            self.result_tree.insert("", "end", values=row_values, tags=tags)
        
        # Конфигурация тегов для подсветки
        self.result_tree.tag_configure("non_zero_row", background='#e6ffe6')
    
    def go_back(self):
        """Закрыть транспортную задачу"""
        # Эта функция будет переопределена в SimplexGUI
        pass

# === Классы симплекс-метода ===
class SimplexSolver:
    def __init__(self):
        self.num_constraints = 0
        self.num_variables = 0
        self.num_slack = 0
        self.num_artificial = 0
        self.original_A = []
        self.original_b = []
        self.obj = []
        self.table = []
        self.basis = []
        self.nonbasis = []
        self.solution = []
        self.is_maximization = True
        self.was_minimization = False
        self.use_dual_simplex = False
        self.use_artificial = False
        self._saved_obj_before_phase1 = None
        self.iteration_log = []  # Новое: для хранения шагов решения
        self.current_iteration = 0  # Новое: счетчик итераций
    
    def convert_to_canonical(self, constraints: list, objective: str):
        coeffs, max_idx = parse_expression(objective)
        self.num_variables = max_idx
        slack = 0
        for cons in constraints:
            if "<=" in cons or ">=" in cons:
                slack += 1
        self.num_slack = slack
        self.num_constraints = len(constraints)
        
        lower = objective.lower()
        self.is_maximization = ("min" not in lower)
        self.was_minimization = not self.is_maximization
        
        total_vars = self.num_variables + self.num_slack
        self.obj = [0.0] * total_vars
        for idx, val in coeffs.items():
            if idx - 1 >= len(self.obj):
                self.obj += [0.0] * (idx - 1 - len(self.obj) + 1)
            self.obj[idx - 1] = val
        
        if self.was_minimization:
            for i in range(len(self.obj)):
                self.obj[i] = -self.obj[i]
            self.is_maximization = True
        
        var_total_no_art = self.num_variables + self.num_slack
        tempA = [[0.0] * var_total_no_art for _ in range(self.num_constraints)]
        b = [0.0] * self.num_constraints
        
        slack_idx = 0
        for i, cons in enumerate(constraints):
            expr = cons
            rhs_val = 0.0
            inequality = 0
            if '=' in expr:
                eqpos = expr.rfind('=')
                rhs_str = expr[eqpos + 1:]
                try:
                    rhs_val = float(rhs_str)
                except:
                    rhs_val = 0.0
                if eqpos > 0:
                    ch = expr[eqpos - 1]
                    if ch == '<':
                        inequality = 1
                        expr_left = expr[:eqpos - 1]
                    elif ch == '>':
                        inequality = 2
                        expr_left = expr[:eqpos - 1]
                    else:
                        inequality = 0
                        expr_left = expr[:eqpos]
                else:
                    inequality = 0
                    expr_left = expr[:eqpos]
            else:
                expr_left = expr
            
            coeffs_row, maxidx_row = parse_expression(expr_left)
            if maxidx_row > self.num_variables:
                needed = maxidx_row - self.num_variables
                self.num_variables = maxidx_row
                for rr in tempA:
                    rr.extend([0.0] * needed)
                self.obj.extend([0.0] * needed)
            
            for vidx, vcoeff in coeffs_row.items():
                tempA[i][vidx - 1] = vcoeff
            
            if inequality == 1:
                col = self.num_variables + slack_idx
                tempA[i][col] = 1.0
                slack_idx += 1
            elif inequality == 2:
                col = self.num_variables + slack_idx
                tempA[i][col] = -1.0
                slack_idx += 1
            
            b[i] = rhs_val
        
        self.num_slack = slack_idx
        var_total_no_art = self.num_variables + self.num_slack
        if len(self.obj) < var_total_no_art:
            self.obj += [0.0] * (var_total_no_art - len(self.obj))
        else:
            self.obj = self.obj[:var_total_no_art]
        
        self.original_A = deepcopy(tempA)
        self.original_b = deepcopy(b)
        
        if not self.use_dual_simplex:
            for i in range(self.num_constraints):
                if self.original_b[i] < -EPS:
                    for j in range(var_total_no_art):
                        self.original_A[i][j] = -self.original_A[i][j]
                    self.original_b[i] = -self.original_b[i]
        
        self.find_initial_basis()
        
        if len(self.basis) < self.num_constraints:
            self.use_artificial = True
            self.num_artificial = self.num_constraints - len(self.basis)
            self.add_artificial_basis()
        else:
            self.use_artificial = False
            self.num_artificial = 0
            self._saved_obj_before_phase1 = deepcopy(self.obj)
            self.build_table_from_original()
            
            # Новое: логируем начальную симплекс-таблицу
            self.iteration_log.append(self.create_iteration_log_entry("Начальная симплекс-таблица"))
    
    def create_iteration_log_entry(self, title=""):
        """Создание записи о текущем состоянии для лога итераций"""
        log_entry = {
            'iteration': self.current_iteration,
            'title': title,
            'basis': self.basis.copy(),
            'nonbasis': self.nonbasis.copy(),
            'table': deepcopy(self.table),
            'solution': self.solution.copy(),
            'obj_value': self.table[-1][-1] if self.table else 0.0
        }
        return log_entry
    
    def print_current_table(self):
        """Вывод текущей симплекс-таблицы"""
        if not self.table:
            return "Таблица не построена"
        
        output = []
        rows = len(self.table)
        cols = len(self.table[0])
        
        # Заголовок
        output.append(f"\n{'='*80}")
        output.append(f"Итерация {self.current_iteration}: Симплекс-таблица")
        if self.use_artificial:
            output.append("Фаза I (искусственный базис)")
        output.append(f"{'='*80}")
        
        # Заголовки столбцов
        header = "Базис | "
        for j in self.nonbasis:
            var_name = self.get_variable_name(j)
            header += f"{var_name:>10} | "
        header += "Решение"
        output.append(header)
        
        # Разделитель
        output.append("-" * (len(header) + 10))
        
        # Строки таблицы
        for i in range(rows - 1):
            basis_var = self.basis[i] if i < len(self.basis) else -1
            row_str = f"{self.get_variable_name(basis_var):>6} | "
            for j in range(cols - 1):
                row_str += f"{self.table[i][j]:>10.4f} | "
            row_str += f"{self.table[i][-1]:>10.4f}"
            output.append(row_str)
        
        # Строка оценок
        output.append("-" * (len(header) + 10))
        row_str = "Δ      | "
        for j in range(cols - 1):
            row_str += f"{self.table[-1][j]:>10.4f} | "
        row_str += f"{self.table[-1][-1]:>10.4f}"
        output.append(row_str)
        
        # Текущее решение
        output.append(f"\nТекущее решение:")
        for i, var in enumerate(self.basis):
            if var < len(self.solution):
                output.append(f"  {self.get_variable_name(var)} = {self.solution[var]:.6f}")
        
        output.append(f"Значение целевой функции: {self.table[-1][-1]:.6f}")
        
        return "\n".join(output)
    
    def get_variable_name(self, idx):
        """Получение имени переменной по индексу"""
        if idx < self.num_variables:
            return f"x{idx+1}"
        elif idx < self.num_variables + self.num_slack:
            return f"s{idx - self.num_variables + 1}"
        elif idx < self.num_variables + self.num_slack + self.num_artificial:
            return f"a{idx - self.num_variables - self.num_slack + 1}"
        else:
            return f"v{idx+1}"
    
    def find_initial_basis(self):
        self.basis = []
        used_row = [False] * self.num_constraints
        total_vars = self.num_variables + self.num_slack
        
        if self.use_dual_simplex:
            for j in range(total_vars):
                unit_row = -1
                is_unit = True
                unit_value = 0.0
                for i in range(self.num_constraints):
                    v = self.original_A[i][j]
                    if abs(abs(v) - 1.0) < EPS:
                        if unit_row == -1:
                            unit_row = i
                            unit_value = v
                        else:
                            is_unit = False
                            break
                    elif abs(v) > EPS:
                        is_unit = False
                        break
                if is_unit and unit_row != -1 and (not used_row[unit_row]):
                    if unit_value < -0.5:
                        for col in range(total_vars):
                            self.original_A[unit_row][col] = -self.original_A[unit_row][col]
                        self.original_b[unit_row] = -self.original_b[unit_row]
                    self.basis.append(j)
                    used_row[unit_row] = True
            
            for j in range(total_vars):
                unit_row = -1
                is_unit = True
                for i in range(self.num_constraints):
                    v = self.original_A[i][j]
                    if abs(v - 1.0) < EPS:
                        if unit_row == -1:
                            unit_row = i
                        else:
                            is_unit = False
                            break
                    elif abs(v) > EPS:
                        is_unit = False
                        break
                if is_unit and unit_row != -1 and (not used_row[unit_row]):
                    self.basis.append(j)
                    used_row[unit_row] = True
        else:
            for j in range(self.num_variables, self.num_variables + self.num_slack):
                unit_row = -1
                is_unit = True
                for i in range(self.num_constraints):
                    v = self.original_A[i][j]
                    if abs(v - 1.0) < EPS:
                        if unit_row == -1:
                            unit_row = i
                        else:
                            is_unit = False
                            break
                    elif abs(v) > EPS:
                        is_unit = False
                        break
                if is_unit and unit_row != -1 and not used_row[unit_row]:
                    self.basis.append(j)
                    used_row[unit_row] = True
            
            for j in range(self.num_variables):
                unit_row = -1
                is_unit = True
                for i in range(self.num_constraints):
                    v = self.original_A[i][j]
                    if abs(v - 1.0) < EPS:
                        if unit_row == -1:
                            unit_row = i
                        else:
                            is_unit = False
                            break
                    elif abs(v) > EPS:
                        is_unit = False
                        break
                if is_unit and unit_row != -1 and not used_row[unit_row]:
                    self.basis.append(j)
                    used_row[unit_row] = True
        
        self.nonbasis = [j for j in range(self.num_variables + self.num_slack) if j not in self.basis]
    
    def add_artificial_basis(self):
        total_no_art = self.num_variables + self.num_slack
        has_basis_row = [False] * self.num_constraints
        for var in self.basis:
            for i in range(self.num_constraints):
                if var < len(self.original_A[i]) and abs(self.original_A[i][var] - 1.0) < EPS and all(abs(self.original_A[r][var]) < EPS if r != i else True for r in range(self.num_constraints)):
                    has_basis_row[i] = True
                    break
        
        self.num_artificial = self.num_constraints - sum(1 for x in has_basis_row if x)
        ext_total = total_no_art + self.num_artificial
        extendedA = [[0.0] * ext_total for _ in range(self.num_constraints)]
        for i in range(self.num_constraints):
            for j in range(total_no_art):
                extendedA[i][j] = self.original_A[i][j] if j < len(self.original_A[i]) else 0.0
        b = deepcopy(self.original_b)
        
        artificial_index = 0
        artificial_var_indices = []
        for i in range(self.num_constraints):
            if not has_basis_row[i]:
                col = total_no_art + artificial_index
                extendedA[i][col] = 1.0
                artificial_var_indices.append(col)
                artificial_index += 1
        
        self._saved_obj_before_phase1 = deepcopy(self.obj)
        
        obj_phase1 = [0.0] * ext_total
        for col in artificial_var_indices:
            obj_phase1[col] = -1.0
        
        new_basis = []
        used_row = [False] * self.num_constraints
        for var in self.basis:
            found_row = -1
            for r in range(self.num_constraints):
                if var < len(extendedA[r]) and abs(extendedA[r][var] - 1.0) < EPS and all(abs(extendedA[rr][var]) < EPS if rr != r else True for rr in range(self.num_constraints)):
                    found_row = r
                    break
            if found_row != -1 and (not used_row[found_row]):
                new_basis.append(var)
                used_row[found_row] = True
        
        art_idx_local = 0
        for i in range(self.num_constraints):
            if not used_row[i]:
                col = total_no_art + art_idx_local
                new_basis.append(col)
                used_row[i] = True
                art_idx_local += 1
        
        new_nonbasis = [j for j in range(ext_total) if j not in new_basis]
        
        rows = len(new_basis) + 1
        cols = len(new_nonbasis) + 1
        table = [[0.0 for _ in range(cols)] for _ in range(rows)]
        solution = [0.0] * ext_total
        
        for i_row, basis_var in enumerate(new_basis):
            row_idx = -1
            for r in range(self.num_constraints):
                if basis_var < len(extendedA[r]) and abs(extendedA[r][basis_var] - 1.0) < EPS:
                    is_unit = True
                    for rr in range(self.num_constraints):
                        if rr != r and abs(extendedA[rr][basis_var]) > EPS:
                            is_unit = False
                            break
                    if is_unit:
                        row_idx = r
                        break
            if row_idx == -1:
                for r in range(self.num_constraints):
                    if abs(extendedA[r][basis_var]) > EPS:
                        row_idx = r
                        break
            if row_idx == -1:
                row_idx = 0
            
            for j_col, nb_var in enumerate(new_nonbasis):
                table[i_row][j_col] = extendedA[row_idx][nb_var] if nb_var < len(extendedA[row_idx]) else 0.0
            table[i_row][cols - 1] = b[row_idx]
            solution[basis_var] = table[i_row][cols - 1]
        
        for j_col, nb_var in enumerate(new_nonbasis):
            delta = obj_phase1[nb_var] if nb_var < len(obj_phase1) else 0.0
            for i_row, basis_var in enumerate(new_basis):
                cb = obj_phase1[basis_var] if basis_var < len(obj_phase1) else 0.0
                delta -= cb * table[i_row][j_col]
            table[rows - 1][j_col] = -delta
        
        current_obj_val = 0.0
        for i_row, basis_var in enumerate(new_basis):
            cb = obj_phase1[basis_var] if basis_var < len(obj_phase1) else 0.0
            current_obj_val += cb * solution[basis_var]
        table[rows - 1][cols - 1] = current_obj_val
        
        self.table = table
        self.basis = new_basis
        self.nonbasis = new_nonbasis
        self.solution = solution
        self._phase1_artificial_indices = artificial_var_indices
        self._phase1_total_vars = ext_total
        self._extendedA = extendedA
        self._extended_b = b
        
        # Новое: логируем таблицу искусственного базиса
        self.iteration_log.append(self.create_iteration_log_entry("Искусственный базис (Фаза I)"))
    
    def build_table_from_original(self):
        total_vars = self.num_variables + self.num_slack + self.num_artificial
        self.solution = [0.0] * max(total_vars, len(self.solution))
        rows = len(self.basis) + 1
        cols = len(self.nonbasis) + 1
        table = [[0.0 for _ in range(cols)] for _ in range(rows)]
        
        for i_row, basis_var in enumerate(self.basis):
            row_idx = -1
            for r in range(self.num_constraints):
                if basis_var < len(self.original_A[r]) and abs(self.original_A[r][basis_var] - 1.0) < EPS:
                    is_unit = True
                    for rr in range(self.num_constraints):
                        if rr != r and basis_var < len(self.original_A[rr]) and abs(self.original_A[rr][basis_var]) > EPS:
                            is_unit = False
                            break
                    if is_unit:
                        row_idx = r
                        break
            if row_idx == -1 and hasattr(self, "_extendedA"):
                for r in range(self.num_constraints):
                    if basis_var < len(self._extendedA[r]) and abs(self._extendedA[r][basis_var] - 1.0) < EPS:
                        row_idx = r
                        break
            if row_idx == -1:
                row_idx = 0
            
            for j_col, nb_var in enumerate(self.nonbasis):
                if row_idx < len(self.original_A) and nb_var < len(self.original_A[row_idx]):
                    table[i_row][j_col] = self.original_A[row_idx][nb_var]
                elif hasattr(self, "_extendedA") and row_idx < len(self._extendedA) and nb_var < len(self._extendedA[row_idx]):
                    table[i_row][j_col] = self._extendedA[row_idx][nb_var]
                else:
                    table[i_row][j_col] = 0.0
            
            if row_idx < len(self.original_b):
                table[i_row][cols - 1] = self.original_b[row_idx]
            elif hasattr(self, "_extended_b"):
                table[i_row][cols - 1] = self._extended_b[row_idx]
            else:
                table[i_row][cols - 1] = 0.0
            if basis_var < len(self.solution):
                self.solution[basis_var] = table[i_row][cols - 1]
        
        for j_col, nb_var in enumerate(self.nonbasis):
            delta = self.obj[nb_var] if nb_var < len(self.obj) else 0.0
            for i_row, basis_var in enumerate(self.basis):
                cb = self.obj[basis_var] if basis_var < len(self.obj) else 0.0
                delta -= cb * table[i_row][j_col]
            table[rows - 1][j_col] = -delta if self.is_maximization else delta
        
        current_obj_val = 0.0
        for i_row, basis_var in enumerate(self.basis):
            coeff = self.obj[basis_var] if basis_var < len(self.obj) else 0.0
            current_obj_val += coeff * (self.solution[basis_var] if basis_var < len(self.solution) else 0.0)
        table[rows - 1][cols - 1] = current_obj_val
        
        self.table = table
    
    def find_pivot_column(self):
        last_row = len(self.table) - 1
        pivot_col = -1
        min_val = 0.0
        for j in range(len(self.table[0]) - 1):
            v = self.table[last_row][j]
            if v < min_val - EPS:
                min_val = v
                pivot_col = j
        return pivot_col
    
    def find_pivot_row(self, pivot_col):
        pivot_row = -1
        min_ratio = float('inf')
        for i in range(len(self.table) - 1):
            a_ij = self.table[i][pivot_col]
            if a_ij > EPS:
                ratio = self.table[i][-1] / a_ij
                if ratio < min_ratio - EPS:
                    min_ratio = ratio
                    pivot_row = i
        return pivot_row
    
    def perform_pivot(self, pivot_row, pivot_col):
        rows = len(self.table)
        cols = len(self.table[0])
        old = deepcopy(self.table)
        pivot_elem = old[pivot_row][pivot_col]
        if abs(pivot_elem) < EPS:
            raise RuntimeError("Pivot element is zero!")
        
        # Новое: логируем информацию о разрешающем элементе
        entering_var = self.nonbasis[pivot_col]
        leaving_var = self.basis[pivot_row]
        print(f"\nШаг {self.current_iteration}:")
        print(f"  Разрешающий столбец: {self.get_variable_name(entering_var)} (столбец {pivot_col})")
        print(f"  Разрешающая строка: {self.get_variable_name(leaving_var)} (строка {pivot_row})")
        print(f"  Разрешающий элемент: a[{pivot_row}][{pivot_col}] = {pivot_elem:.6f}")
        
        # Вычисляем отношения для определения разрешающей строки
        if pivot_elem > EPS:
            print(f"  Отношения (b_i / a_i{entering_var+1}):")
            for i in range(rows - 1):
                a_val = old[i][pivot_col]
                b_val = old[i][-1]
                if a_val > EPS:
                    ratio = b_val / a_val
                    marker = " ← min" if i == pivot_row else ""
                    print(f"    Строка {i}: {b_val:.4f} / {a_val:.4f} = {ratio:.4f}{marker}")
        
        for j in range(cols):
            self.table[pivot_row][j] = old[pivot_row][j] / pivot_elem
        
        for i in range(rows):
            if i == pivot_row:
                continue
            factor = old[i][pivot_col] / pivot_elem
            for j in range(cols):
                self.table[i][j] = old[i][j] - factor * old[pivot_row][j]
        
        self.basis[pivot_row] = entering_var
        self.nonbasis[pivot_col] = leaving_var
        
        total_vars = max(self.num_variables + self.num_slack + self.num_artificial, max(self.basis + self.nonbasis) + 1 if (self.basis or self.nonbasis) else 0)
        if len(self.solution) < total_vars:
            self.solution = [0.0] * total_vars
        else:
            for k in range(len(self.solution)):
                self.solution[k] = 0.0
        for i_row, bv in enumerate(self.basis):
            self.solution[bv] = self.table[i_row][-1]
    
    def run(self, max_iterations=100):
        iters = 0
        
        if self.use_artificial:
            print("\n" + "="*80)
            print("ФАЗА I: Устранение искусственных переменных")
            print("="*80)
            
            while iters < max_iterations:
                self.current_iteration = iters
                
                # Вывод текущей таблицы
                print(self.print_current_table())
                
                pivot_col = self.find_pivot_column()
                if pivot_col == -1:
                    print("\n✓ Фаза I завершена: все оценки неотрицательны")
                    break
                
                print(f"\nНайден разрешающий столбец: {self.get_variable_name(self.nonbasis[pivot_col])}")
                
                pivot_row = self.find_pivot_row(pivot_col)
                if pivot_row == -1:
                    print("✗ Задача неограничена в фазе I")
                    return False
                
                print(f"Найдена разрешающая строка: {self.get_variable_name(self.basis[pivot_row])}")
                
                self.perform_pivot(pivot_row, pivot_col)
                self.iteration_log.append(self.create_iteration_log_entry(f"Итерация {iters} (Фаза I)"))
                iters += 1
            
            removed_ok = self.remove_artificials()
            if not removed_ok:
                print("✗ Не удалось удалить искусственные переменные")
                return False
            
            if self._saved_obj_before_phase1 is not None:
                self.obj = deepcopy(self._saved_obj_before_phase1)
            
            self.num_artificial = 0
            self.switch_to_original_objective()
            
            print("\n" + "="*80)
            print("ФАЗА II: Решение исходной задачи")
            print("="*80)
            
            self.iteration_log.append(self.create_iteration_log_entry("Начало Фазы II"))
            iters = 0
        
        while iters < max_iterations:
            self.current_iteration = iters
            
            # Вывод текущей таблицы
            print(self.print_current_table())
            
            pivot_col = self.find_pivot_column()
            if pivot_col == -1:
                print("\n✓ Оптимальное решение найдено: все оценки неотрицательны")
                self.iteration_log.append(self.create_iteration_log_entry("Оптимальное решение"))
                return True
            
            print(f"\nНайден разрешающий столбец: {self.get_variable_name(self.nonbasis[pivot_col])}")
            
            pivot_row = self.find_pivot_row(pivot_col)
            if pivot_row == -1:
                print("✗ Задача неограничена")
                return False
            
            print(f"Найдена разрешающая строка: {self.get_variable_name(self.basis[pivot_row])}")
            
            self.perform_pivot(pivot_row, pivot_col)
            self.iteration_log.append(self.create_iteration_log_entry(f"Итерация {iters}"))
            iters += 1
        
        return False
    
    def remove_artificials(self):
        max_attempts = 20
        attempts = 0
        changed = True
        while changed and attempts < max_attempts:
            changed = False
            attempts += 1
            i = 0
            while i < len(self.basis):
                bv = self.basis[i]
                if bv >= self.num_variables + self.num_slack:
                    pivot_col = -1
                    for j_col, nb in enumerate(self.nonbasis):
                        if abs(self.table[i][j_col]) > EPS and nb < self.num_variables + self.num_slack:
                            pivot_col = j_col
                            break
                    if pivot_col != -1:
                        print(f"Удаляем искусственную переменную {self.get_variable_name(bv)}")
                        self.perform_pivot(i, pivot_col)
                        changed = True
                        i = 0
                        continue
                    else:
                        if abs(self.table[i][-1]) < EPS:
                            print(f"Искусственная переменная {self.get_variable_name(bv)} в базисе с нулевым значением")
                            del self.basis[i]
                            del self.table[i]
                            changed = True
                            continue
                        else:
                            return False
                i += 1
        
        final_ok = all(bv < self.num_variables + self.num_slack for bv in self.basis)
        if final_ok:
            new_nonbasis = [nb for nb in self.nonbasis if nb < self.num_variables + self.num_slack]
            new_table = []
            for r in range(len(self.table)):
                new_row = []
                for j_col, nb in enumerate(self.nonbasis):
                    if nb < self.num_variables + self.num_slack:
                        new_row.append(self.table[r][j_col])
                new_row.append(self.table[r][-1])
                new_table.append(new_row)
            self.table = new_table
            self.nonbasis = new_nonbasis
            self.solution = self.solution[:self.num_variables + self.num_slack]
            print("✓ Все искусственные переменные удалены")
            return True
        return False
    
    def switch_to_original_objective(self):
        rows = len(self.table)
        cols = len(self.table[0])
        
        max_index = 0
        if self.basis:
            max_index = max(max_index, max(self.basis))
        if self.nonbasis:
            max_index = max(max_index, max(self.nonbasis))
        if len(self.obj) <= max_index:
            self.obj += [0.0] * (max_index + 1 - len(self.obj))
        
        for j_col, nb_var in enumerate(self.nonbasis):
            delta = self.obj[nb_var] if nb_var < len(self.obj) else 0.0
            for i_row, bv in enumerate(self.basis):
                cb = self.obj[bv] if bv < len(self.obj) else 0.0
                delta -= cb * self.table[i_row][j_col]
            self.table[rows - 1][j_col] = -delta if self.is_maximization else delta
        
        current_obj = 0.0
        for i_row, bv in enumerate(self.basis):
            coeff = self.obj[bv] if bv < len(self.obj) else 0.0
            current_obj += coeff * (self.solution[bv] if bv < len(self.solution) else 0.0)
        self.table[rows - 1][cols - 1] = current_obj
    
    def solve_linear_system(self, A: list, b: list):
        n = len(A)
        if n == 0 or any(len(row) != n for row in A):
            return []
        Ab = [list(row) + [b_i] for row, b_i in zip(A, b)]
        for i in range(n):
            max_row = i
            for k in range(i + 1, n):
                if abs(Ab[k][i]) > abs(Ab[max_row][i]):
                    max_row = k
            if abs(Ab[max_row][i]) < EPS:
                return []
            if max_row != i:
                Ab[i], Ab[max_row] = Ab[max_row], Ab[i]
            for k in range(i + 1, n):
                factor = Ab[k][i] / Ab[i][i]
                for j in range(i, n + 1):
                    Ab[k][j] -= factor * Ab[i][j]
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            xi = Ab[i][n]
            for j in range(i + 1, n):
                xi -= Ab[i][j] * x[j]
            if abs(Ab[i][i]) < EPS:
                return []
            xi /= Ab[i][i]
            x[i] = xi
        return x
    
    def build_dual_problem(self):
        """
        Построение двойственной задачи с выводом подробной информации.
        """
        print("\n" + "="*80)
        print(" " * 30 + "ПОСТРОЕНИЕ ДВОЙСТВЕННОЙ ЗАДАЧИ")
        print("="*80)
        
        # Определяем тип двойственной задачи
        dual_is_max = not self.is_maximization
        
        # Коэффициенты целевой функции двойственной задачи = правые части ограничений прямой
        dual_obj = deepcopy(self.original_b)
        
        # Коэффициенты ограничений двойственной задачи = транспонированная матрица A
        dual_constraints = []
        for j in range(self.num_variables):
            row = [self.original_A[i][j] for i in range(self.num_constraints)]
            rhs = self.obj[j] if j < len(self.obj) else 0.0
            row.append(rhs)
            dual_constraints.append(row)
        
        print("\n📋 ДВОЙСТВЕННАЯ ЗАДАЧА:")
        print("-" * 80)
        
        # Целевая функция двойственной задачи
        print("Целевая функция: ", end='')
        if dual_is_max:
            print("max: ", end='')
        else:
            print("min: ", end='')
        
        first = True
        for i, coef in enumerate(dual_obj):
            if abs(coef) > EPS:
                if not first and coef >= 0:
                    print(" + ", end='')
                elif not first and coef < 0:
                    print(" - ", end='')
                elif first and coef < 0:
                    print("-", end='')
            
                if abs(abs(coef) - 1.0) > EPS:
                    print(f"{abs(coef):.4f}", end='')
                print(f"y{i+1}", end='')
                first = False
        
        if first:  # Если все коэффициенты нулевые
            print("0", end='')
        print()
        
        # Ограничения двойственной задачи
        print("\nОграничения:")
        for j in range(len(dual_constraints)):
            print(f"  {j+1:2d}. ", end='')
        
            first = True
            for i in range(self.num_constraints):
                coef = dual_constraints[j][i]
                if abs(coef) > EPS:
                    if not first and coef >= 0:
                        print(" + ", end='')
                    elif not first and coef < 0:
                        print(" - ", end='')
                    elif first and coef < 0:
                        print("-", end='')
                
                    if abs(abs(coef) - 1.0) > EPS:
                        print(f"{abs(coef):.4f}", end='')
                    print(f"y{i+1}", end='')
                    first = False
        
            if first:  # Если все коэффициенты нулевые
                print("0", end='')
            
            # Знак неравенства зависит от типа переменной прямой задачи
            print(f" {'≥' if self.is_maximization else '≤'} ", end='')
            
            rhs = dual_constraints[j][-1]
            if abs(rhs) < EPS:
                print("0", end='')
            else:
                print(f"{rhs:.4f}", end='')
            print()
        
        # Условия неотрицательности/неположительности двойственных переменных
        print("\nУсловия на знак двойственных переменных:")
        for i in range(self.num_constraints):
            if dual_is_max:  # Для максимизации двойственной - y_i ≥ 0
                print(f"  y{i+1} ≥ 0")
            else:  # Для минимизации двойственной - y_i ≤ 0
                print(f"  y{i+1} ≤ 0")
        
        # Сохраняем данные двойственной задачи
        self._dual_obj = dual_obj
        self._dual_constraints = dual_constraints
        self._dual_is_max = dual_is_max
        
        print("\n" + "="*80)
        print("✅ ДВОЙСТВЕННАЯ ЗАДАЧА ПОСТРОЕНА")
        print("="*80)
        
        return dual_obj, dual_constraints, dual_is_max
    
    def solve_dual_from_basis(self):
        m = self.num_constraints
        if m == 0:
            return None
        
        if len(self.basis) != m:
            return None
        
        B = []
        for i in range(m):
            row = []
            for bv in self.basis:
                if bv < len(self.original_A[i]):
                    row.append(self.original_A[i][bv])
                else:
                    row.append(0.0)
            B.append(row)
        
        Bt = list(map(list, zip(*B)))
        
        c_B = []
        for bv in self.basis:
            if bv < len(self.obj):
                c_B.append(self.obj[bv])
            else:
                c_B.append(0.0)
        
        y = self.solve_linear_system(Bt, c_B)
        if not y:
            return None
        
        return y
    
    def solve_dual_from_table(self):
        m = self.num_constraints
        
        if not self.table or len(self.table) < 2:
            return None
        
        y = []
        for i in range(m):
            bv = self.basis[i]
            y_val = 0.0
            if bv < len(self.obj):
                y_val = self.obj[bv]
            y.append(y_val)
        
        return y


    def solve_dual_from_complementary_slackness(self):
        """
        Вычисление двойственных переменных через условия дополняющей нежесткости.
        """
        print("\n=== ВЫЧИСЛЕНИЕ ДВОЙСТВЕННОЙ ЧЕРЕЗ КОМПЛЕМЕНТАРНОСТЬ ===")
        
        m = self.num_constraints
        
        if not self.basis or len(self.basis) != m:
            print("Базис неполный или пуст — невозможно восстановить двойственные переменные.")
            return None
        
        # Способ 1: Решение через систему уравнений B^T * y = c_B
        print("1. Решение через систему уравнений B^T * y = c_B")
        
        # Создаем матрицу базисных столбцов
        B = []
        for i in range(m):
            row = []
            for bv in self.basis:
                if bv < len(self.original_A[i]):
                    row.append(self.original_A[i][bv])
                else:
                    row.append(0.0)
            B.append(row)
        
        # Транспонируем матрицу B
        Bt = list(map(list, zip(*B)))
        
        # Создаем вектор c_B
        c_B = []
        for bv in self.basis:
            if bv < len(self.obj):
                c_B.append(self.obj[bv])
            else:
                c_B.append(0.0)
        
        # Решаем систему B^T * y = c_B
        y = self.solve_linear_system(Bt, c_B)
        
        if y:
            print("✅ Двойственные переменные найдены через базис:")
            for i, yi in enumerate(y):
                print(f"  y{i+1} = {yi:.6f}")
            self._dual_solution = y
            return y
        
        # Способ 2: Если не удалось решить систему, пробуем через симплекс-таблицу
        print("2. Решение через симплекс-таблицу")
        
        if not self.table or len(self.table) < m:
            print("❌ Таблица недостаточна для вычисления двойственных переменных.")
            return None
        
        # Для двойственных переменных: y_i = -Delta_(slack_i) для максимизации
        # или y_i = Delta_(slack_i) для минимизации
        y = []
        
        # Находим индексы slack переменных в небазисе
        slack_indices = []
        for j, nb in enumerate(self.nonbasis):
            if nb >= self.num_variables and nb < self.num_variables + self.num_slack:
                slack_indices.append(j)
        
        # Если есть slack переменные в небазисе
        if slack_indices:
            for i in range(m):
                y_val = 0.0
                # Ищем slack переменную, соответствующую i-му ограничению
                # В простом случае: каждой строке соответствует одна slack переменная
                for j in slack_indices:
                    if j < len(self.table[i]):  # Проверяем, что индекс существует
                        if abs(self.table[i][j]) > EPS:
                            # Берем значение из последней строки таблицы (строки оценок)
                            if self.is_maximization:
                                y_val = -self.table[-1][j] if j < len(self.table[-1]) else 0.0
                            else:
                                y_val = self.table[-1][j] if j < len(self.table[-1]) else 0.0
                            break
                y.append(y_val)
        else:
            # Если нет slack переменных в небазисе, пробуем другой подход
            print("  Slack переменные в базисе. Используем альтернативный метод...")
            
            # В оптимальной таблице для двойственных переменных:
            # y_i = значение в строке оценок под переменной искусственной/слабой
            y = [0.0] * m
            
            # Для максимизации: y_i = -Delta_(соответствующей переменной)
            last_row = self.table[-1]
            for i in range(m):
                # Ищем переменную, соответствующую i-му ограничению
                for j, nb in enumerate(self.nonbasis):
                    if j < len(last_row):
                        # Упрощенный подход: распределяем значения
                        y[i] = -last_row[j] if self.is_maximization else last_row[j]
                        break
        
        print(" Двойственные переменные найдены через таблицу:")
        for i, yi in enumerate(y):
            print(f"  y{i+1} = {yi:.6f}")
        
        self._dual_solution = y
        return y

    def get_optimal_x_vector(self):
        """
        Формирует вектор оптимального плана x*:
        - небазисные переменные = 0
        - базисные переменные = значения из столбца b
        """
        x = [0.0] * self.num_original_vars

        for row_idx, var_idx in enumerate(self.basis):
            # учитываем только исходные переменные (x1, x2, ...)
            if var_idx < self.num_original_vars:
                x[var_idx] = self.table[row_idx][-1]

        return x

    def print_solution(self):
        """Вывод оптимального решения с промежуточными шагами"""
        print("\n" + "="*80)
        print(" " * 30 + "ИСТОРИЯ РЕШЕНИЯ СИМПЛЕКС-МЕТОДОМ")
        print("="*80)
        
        # Выводим все промежуточные шаги
        for i, log_entry in enumerate(self.iteration_log):
            print(f"\n{'='*60}")
            print(f"ШАГ {i}: {log_entry['title']}")
            print(f"{'='*60}")
            
            # Восстанавливаем состояние на этом шаге
            self.table = deepcopy(log_entry['table'])
            self.basis = log_entry['basis'].copy()
            self.nonbasis = log_entry['nonbasis'].copy()
            self.solution = log_entry['solution'].copy()
            self.current_iteration = i
            
            # Выводим таблицу
            print(self.print_current_table())
        
        # Выводим итоговое решение
        print("\n" + "="*80)
        print(" " * 30 + "ИТОГОВОЕ РЕШЕНИЕ")
        print("="*80)
        
        objective_value = 0.0
        for i in range(self.num_variables):
            coeff = self.obj[i] if i < len(self.obj) else 0.0
            objective_value += ((-coeff) if self.was_minimization else coeff) * (self.solution[i] if i < len(self.solution) else 0.0)
        
        print("\nОптимальные значения переменных:")
        for i in range(self.num_variables):
            val = self.solution[i] if i < len(self.solution) else 0.0
            print(f"  x{i+1} = {fmt(val)}")



        print(f"\nЗначение целевой функции: {fmt(objective_value)}")
        print("(минимум)" if self.was_minimization else "(максимум)")

        
        # Выводим значения slack переменных
        if self.num_slack > 0:
            print("\nЗначения дополнительных (slack) переменных:")
            for i in range(self.num_slack):
                idx = self.num_variables + i
                val = self.solution[idx] if idx < len(self.solution) else 0.0
                print(f"  s{i+1} = {fmt(val)}")
        
        print(f"\nКоличество итераций: {len(self.iteration_log) - 1}")

class DualSimplexSolver(SimplexSolver):
    def __init__(self):
        super().__init__()
        self.use_dual_simplex = True
        self.has_negative_deltas = False
        self.substitution_values = []
        self.substitution_constant = 0.0
    
    def has_negative_delta_estimates(self):
        if not self.table:
            return False
        lastrow = self.table[-1]
        for j in range(len(lastrow) - 1):
            if lastrow[j] < -EPS:
                return True
        return False
    
    def perform_variable_substitution(self):
        max_val = 0.0
        for i in range(len(self.table) - 1):
            bval = self.table[i][-1]
            if bval > max_val:
                max_val = bval
        if max_val < EPS:
            max_val = 5.0
        
        self.substitution_values = [max_val] * self.num_variables
        self.substitution_constant = 0.0
        for i in range(self.num_variables):
            if i < len(self.obj):
                self.substitution_constant += self.obj[i] * max_val
                self.obj[i] = -self.obj[i]
        
        for i in range(len(self.table) - 1):
            constraint_constant = 0.0
            for j in range(self.num_variables):
                constraint_constant += self.table[i][j] * max_val
            for j in range(self.num_variables):
                self.table[i][j] = -self.table[i][j]
            self.table[i][-1] = self.table[i][-1] - constraint_constant
        
        rows = len(self.table)
        for j_col, nb in enumerate(self.nonbasis):
            delta = self.obj[nb] if nb < len(self.obj) else 0.0
            for i_row, bv in enumerate(self.basis):
                cb = self.obj[bv] if bv < len(self.obj) else 0.0
                delta -= cb * self.table[i_row][j_col]
            self.table[rows - 1][j_col] = -delta if self.is_maximization else delta
        
        current_obj = self.substitution_constant
        for i_row, bv in enumerate(self.basis):
            cb = self.obj[bv] if bv < len(self.obj) else 0.0
            current_obj += cb * (self.solution[bv] if bv < len(self.solution) else 0.0)
        self.table[rows - 1][-1] = current_obj
    
    def revert_variable_substitution(self):
        for i in range(self.num_variables):
            if i < len(self.solution):
                new_val = self.substitution_values[i] - self.solution[i]
                self.solution[i] = new_val
        for i in range(self.num_variables):
            if i < len(self.obj):
                self.obj[i] = -self.obj[i]
    
    def find_dual_pivot_row(self):
        pivot_row = -1
        min_val = 0.0
        for i in range(len(self.table) - 1):
            bval = self.table[i][-1]
            if bval < min_val - EPS:
                min_val = bval
                pivot_row = i
        return pivot_row
    
    def find_dual_pivot_col(self, pivot_row):
        pivot_col = -1
        min_ratio = float('inf')
        for j in range(len(self.table[0]) - 1):
            a = self.table[pivot_row][j]
            if a < -EPS:
                numerator = abs(self.table[-1][j])
                denom = abs(a)
                if denom > EPS:
                    ratio = numerator / denom
                    if ratio < min_ratio - EPS:
                        min_ratio = ratio
                        pivot_col = j
        return pivot_col
    
    def run(self, max_iterations=100):
        if self.has_negative_delta_estimates():
            self.perform_variable_substitution()
            self.has_negative_deltas = True
        
        iters = 0
        while iters < max_iterations:
            self.current_iteration = iters
            
            # Вывод текущей таблицы (как в родительском классе)
            print(self.print_current_table())
            
            all_b_positive = all(self.table[i][-1] >= -EPS for i in range(len(self.table) - 1))
            if all_b_positive:
                if self.has_negative_deltas:
                    self.revert_variable_substitution()
                return True
            pivot_row = self.find_dual_pivot_row()
            if pivot_row == -1:
                return True
            pivot_col = self.find_dual_pivot_col(pivot_row)
            if pivot_col == -1:
                return False
            
            # Логируем шаг
            entering_var = self.nonbasis[pivot_col]
            leaving_var = self.basis[pivot_row]
            print(f"\nШаг {iters}:")
            print(f"  Разрешающая строка: {self.get_variable_name(leaving_var)} (строка {pivot_row})")
            print(f"  Разрешающий столбец: {self.get_variable_name(entering_var)} (столбец {pivot_col})")
            
            self.perform_pivot(pivot_row, pivot_col)
            self.iteration_log.append(self.create_iteration_log_entry(f"Итерация {iters} (двойственный симплекс)"))
            iters += 1
        return False

# === Главный класс приложения ===
class SimplexGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Симплекс-метод и Транспортная задача")
        self.root.geometry("1400x900")
        
        self.setup_ui()
        self.center_window(self.root)
    
    def center_window(self, window):
        window.update_idletasks()
        width = window.winfo_width()
        height = window.winfo_height()
        x = (window.winfo_screenwidth() // 2) - (width // 2)
        y = (window.winfo_screenheight() // 2) - (height // 2)
        window.geometry(f'{width}x{height}+{x}+{y}')
    
    def setup_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Вкладка симплекс-метода
        simplex_frame = ttk.Frame(self.notebook)
        self.notebook.add(simplex_frame, text="Симплекс-метод")
        self.setup_simplex_tab(simplex_frame)
        
        # Вкладка транспортной задачи
        transport_frame = ttk.Frame(self.notebook)
        self.notebook.add(transport_frame, text="Транспортная задача")
        self.setup_transport_tab(transport_frame)
        
        # Статус бар
        self.status_bar = ttk.Label(self.root, text="Готово", relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def setup_simplex_tab(self, parent):
        """Настройка вкладки симплекс-метода"""
        main_frame = ttk.Frame(parent)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Левая панель - ввод
        left_frame = ttk.LabelFrame(main_frame, text="Ввод задачи ЛП", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        ttk.Label(left_frame, text="Целевая функция:", font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        self.objective_var = tk.StringVar(value="max 2x1 + 3x2")
        ttk.Entry(left_frame, textvariable=self.objective_var, font=('Arial', 10)).pack(fill=tk.X, pady=(0, 15))
        
        ttk.Label(left_frame, text="Ограничения (по одному в строке):", font=('Arial', 11, 'bold')).pack(anchor=tk.W, pady=(0, 5))
        
        constraints_frame = tk.Frame(left_frame)
        constraints_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        scrollbar = ttk.Scrollbar(constraints_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.constraints_text = tk.Text(constraints_frame, height=10, yscrollcommand=scrollbar.set,
                                       font=('Courier', 10), wrap=tk.WORD)
        self.constraints_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.constraints_text.yview)
        
        self.constraints_text.insert('1.0', "x1 + 2x2 <= 8\n3x1 - x2 >= 2\nx1 + x2 = 5")
        
        # Панель для ввода плана для проверки
        plan_frame = ttk.LabelFrame(left_frame, text="Проверка плана на оптимальность", padding=10)
        plan_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(plan_frame, text="План для проверки (x1,x2,...):").pack(anchor=tk.W, pady=(0, 5))
        self.plan_var = tk.StringVar(value="0,1,0,2")
        ttk.Entry(plan_frame, textvariable=self.plan_var, font=('Arial', 10)).pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(plan_frame, text="ПРОВЕРИТЬ ПЛАН", 
                  command=self.check_plan_optimality,
                  style="Check.TButton").pack(fill=tk.X, pady=(0, 5))
        
        method_frame = ttk.LabelFrame(left_frame, text="Метод решения:", padding=10)
        method_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.method_var = tk.StringVar(value="simplex")

        ttk.Radiobutton(method_frame, text="Симплекс-метод", 
                       variable=self.method_var, value="simplex").pack(anchor=tk.W, padx=10, pady=2)
        ttk.Radiobutton(method_frame, text="Двойственный симплекс", 
                       variable=self.method_var, value="dual").pack(anchor=tk.W, padx=10, pady=2)
        ttk.Radiobutton(method_frame, text="Оба метода", 
                       variable=self.method_var, value="both").pack(anchor=tk.W, padx=10, pady=2)
        
        ttk.Button(left_frame, text="РЕШИТЬ ЗАДАЧУ ЛП", 
                  command=self.solve_simplex, 
                  style="Big.TButton").pack(fill=tk.X, pady=(10, 5))
        
        ttk.Button(left_frame, text="Очистить все", 
                  command=self.clear_simplex_input,
                  style="Warning.TButton").pack(fill=tk.X, pady=(0, 5))
        
        # Правая панель - результаты
        right_frame = ttk.LabelFrame(main_frame, text="Результаты", padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.simplex_output = scrolledtext.ScrolledText(right_frame, wrap=tk.WORD, 
                                                       font=('Consolas', 10))
        self.simplex_output.pack(fill=tk.BOTH, expand=True)
        
        output_buttons_frame = ttk.Frame(right_frame)
        output_buttons_frame.pack(fill=tk.X, pady=(10, 0))
        
        ttk.Button(output_buttons_frame, text="Очистить", 
                  command=lambda: self.clear_output(self.simplex_output)).pack(side=tk.LEFT, padx=2)
        ttk.Button(output_buttons_frame, text="Копировать", 
                  command=self.copy_simplex_output).pack(side=tk.LEFT, padx=2)
        ttk.Button(output_buttons_frame, text="Сохранить", 
                  command=lambda: self.save_output(self.simplex_output)).pack(side=tk.LEFT, padx=2)


    def setup_transport_tab(self, parent):
        """Настройка вкладки с транспортной задачей"""
        transport_main = ttk.Frame(parent)
        transport_main.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Заголовок
        title_label = ttk.Label(transport_main, text="Транспортная задача", 
                               font=('Arial', 16, 'bold'))
        title_label.pack(pady=20)
        
        # Инструкция
        instruction_label = ttk.Label(transport_main, 
                                     text="Для решения транспортной задачи нажмите кнопку ниже:", 
                                     font=('Arial', 12))
        instruction_label.pack(pady=10)
        
        # Кнопка запуска
        open_button = ttk.Button(transport_main, 
                                text="ОТКРЫТЬ ТРАНСПОРТНУЮ ЗАДАЧУ",
                                command=self.open_transport_in_tab,
                                style="Big.TButton")
        open_button.pack(pady=20)
        
        # Фрейм для размещения транспортного GUI
        self.transport_container = ttk.Frame(transport_main)
        self.transport_container.pack(fill=tk.BOTH, expand=True, pady=20)
        
        # Изначально показываем приветствие
        self.show_transport_welcome()
    
    def show_transport_welcome(self):
        """Показать приветственное сообщение в транспортной вкладке"""
        for widget in self.transport_container.winfo_children():
            widget.destroy()
        
        welcome_frame = ttk.Frame(self.transport_container)
        welcome_frame.pack(fill=tk.BOTH, expand=True, pady=50)
        
        ttk.Label(welcome_frame, text="Добро пожаловать в решение транспортных задач!",
                 font=('Arial', 14, 'bold')).pack(pady=10)
        
        ttk.Label(welcome_frame, 
                 text="Транспортная задача позволяет найти оптимальный план перевозок\n"
                      "с минимальными затратами между поставщиками и потребителями.",
                 font=('Arial', 12),
                 justify=tk.CENTER).pack(pady=10)
        
        features = [
            "• Автоматическое балансирование задачи",
            "• Метод северо-западного угла",
            "• Метод минимальной стоимости", 
            "• Оптимизация плана перевозок",
            "• Интерактивное редактирование данных",
            "• Подробное логирование всех шагов решения",
            "• Сохранение результатов в файл"
        ]
        
        for feature in features:
            ttk.Label(welcome_frame, text=feature, font=('Arial', 11)).pack(anchor=tk.W, pady=3, padx=50)
    
    def open_transport_in_tab(self):
        """Открыть транспортную задачу прямо во вкладке"""
        # Очищаем контейнер
        for widget in self.transport_container.winfo_children():
            widget.destroy()
        
        # Создаем транспортный GUI прямо в контейнере
        try:
            self.transport_gui = TransportGUI(self.transport_container)
            
            # Перенаправляем кнопку "Закрыть" для возврата к приветствию
            original_go_back = self.transport_gui.go_back
            
            def custom_go_back():
                self.show_transport_welcome()
            
            self.transport_gui.go_back = custom_go_back
            
            # Обновляем статус
            self.status_bar.config(text="Транспортная задача открыта")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось создать транспортную задачу:\n{str(e)}")
            self.status_bar.config(text="Ошибка создания транспортной задачи")

    def check_plan_optimality(self):
        """Проверка плана на оптимальность по алгоритму из дополняющей нежёсткости (через решение системы для y)."""
        objective = self.objective_var.get().strip()
        constraints_text = self.constraints_text.get('1.0', tk.END).strip()
        plan_text = self.plan_var.get().strip()

        if not objective:
            messagebox.showerror("Ошибка", "Введите целевую функцию!")
            return
        if not constraints_text:
            messagebox.showerror("Ошибка", "Введите ограничения!")
            return
        if not plan_text:
            messagebox.showerror("Ошибка", "Введите план для проверки!")
            return

        self.status_bar.config(text="Проверка плана на оптимальность...")
        self.clear_output(self.simplex_output)

        old_stdout = sys.stdout
        sys.stdout = StringIO()

        try:
            # 0) подготовка данных
            constraints = [line.strip() for line in constraints_text.split('\n') if line.strip()]

            # алгоритм применяется к задаче MAX с ограничениями вида <= (или >=, которые можно привести к <=)
            if objective.lower().startswith("min"):
                raise ValueError(
                    "Данный алгоритм реализован для задач максимизации (max). Для min требуется другая форма двойственной задачи.")

            coeffs_obj, max_idx = parse_expression(objective)
            num_vars = max_idx
            if num_vars <= 0:
                raise ValueError("Не удалось определить количество переменных из целевой функции.")

            plan = parse_plan(plan_text, num_vars)

            # парсим ограничения: A, b, signs + коэффициенты цели c
            A, b, signs, c = self.parse_constraints(constraints, num_vars)

            print("=" * 80)
            print("ПРОВЕРКА ПЛАНА НА ОПТИМАЛЬНОСТЬ")
            print("-" * 80)
            print(f"Целевая функция: {objective}")
            print("Проверяемый план x:", ", ".join(f"x{i + 1}={fmt(v)}" for i, v in enumerate(plan)))

            # 0.1) базовая проверка x >= 0
            if any(v < -EPS for v in plan):
                print("\n0) ПРОВЕРКА ДОПУСТИМОСТИ ПЛАНА:")
                print("План недопустим: есть отрицательные координаты x (а требуется x >= 0).")
                output = sys.stdout.getvalue()
                sys.stdout = old_stdout
                self.simplex_output.insert('1.0', output)
                self.simplex_output.see('1.0')
                self.status_bar.config(text="Проверка плана завершена")
                return

            # 0.2) приводим ограничения к виду Ax <= b (поддерживаем только <= и >=)
            A_leq, b_leq = normalize_constraints_to_leq(A, b, signs)
            m = len(b_leq)

            # 0.3) проверка допустимости: Ax <= b
            print("\n0) ПРОВЕРКА ДОПУСТИМОСТИ ПЛАНА (Ax <= b):")
            feasible = True
            for i in range(m):
                lhs = _dot(A_leq[i], plan)
                if lhs <= b_leq[i] + EPS:
                    print(f"  Ограничение {i + 1}: {fmt(lhs)} <= {fmt(b_leq[i])}  (выполнено)")
                else:
                    feasible = False
                    print(f"  Ограничение {i + 1}: {fmt(lhs)} <= {fmt(b_leq[i])}  (НАРУШЕНО)")
            if not feasible:
                print("\nВывод: план не оптимален, потому что он недопустим (нарушает ограничения).")
                output = sys.stdout.getvalue()
                sys.stdout = old_stdout
                self.simplex_output.insert('1.0', output)
                self.simplex_output.see('1.0')
                self.status_bar.config(text="Проверка плана завершена")
                return

            # 1) множество J: номера переменных, где x_j > 0
            J = [j for j, xj in enumerate(plan) if xj > EPS]
            print("\n1) Строим множество J (индексы переменных, где x_j > 0):")
            if J:
                print("  J =", "{" + ", ".join(str(j + 1) for j in J) + "}")
            else:
                print("  J = {} (все координаты плана равны 0)")

            # 2) множество I: позиции ограничений, где (Ax)_i < b_i
            I = []
            print("\n2) Строим множество I (индексы ограничений, где (Ax)_i < b_i):")
            for i in range(m):
                lhs = _dot(A_leq[i], plan)
                if lhs < b_leq[i] - EPS:
                    I.append(i)
                    print(f"  Ограничение {i + 1}: {fmt(lhs)} < {fmt(b_leq[i])}  -> i входит в I")
                else:
                    print(f"  Ограничение {i + 1}: {fmt(lhs)} = {fmt(b_leq[i])} -> i НЕ входит в I")
            if I:
                print("  I =", "{" + ", ".join(str(i + 1) for i in I) + "}")
            else:
                print("  I = {} (нет строгих запасов, все ограничения активны)")

            # 3) система для y:
            #    для max:  min b^T y,  A^T y >= c,  y >= 0
            #    условия:
            #      - для j из J: (A^T y)_j = c_j
            #      - для i из I: y_i = 0
            print("\n3) Строим систему уравнений для y:")
            print("   Уравнения вида (A^T y)_j = c_j для j из J и y_i = 0 для i из I.")
            print("   Система:")

            def _eq_to_str(coeffs, rhs):
                parts = []
                for idx, a in enumerate(coeffs, start=1):
                    if abs(a) <= EPS:
                        continue
                    sign = "+" if a > 0 else "-"
                    val = abs(a)
                    if not parts:
                        # первый член без ведущего '+'
                        if a < 0:
                            parts.append(f"-{fmt(val)}*y{idx}")
                        else:
                            parts.append(f"{fmt(val)}*y{idx}")
                    else:
                        parts.append(f" {sign} {fmt(val)}*y{idx}")
                left = "".join(parts) if parts else "0"
                return f"    {left} = {fmt(rhs)}"

            # печать уравнений для j из J
            for j in J:
                coeffs = [A_leq[i][j] for i in range(m)]  # коэффициенты при y1..ym
                print(_eq_to_str(coeffs, c[j]))

            # печать уравнений yi = 0 для i из I
            for i in I:
                coeffs = [0.0] * m
                coeffs[i] = 1.0
                print(_eq_to_str(coeffs, 0.0))

            M = []
            d = []

            for j in J:
                eq = [A_leq[i][j] for i in range(m)]
                M.append(eq)
                d.append(c[j])

            for i in I:
                eq = [0.0] * m
                eq[i] = 1.0
                M.append(eq)
                d.append(0.0)

            # 4) решаем систему: нет/бесконечно -> не оптимален (как в алгоритме)
            print("\n4) Решаем систему:")
            status, y, rank = gauss_solve_unique(M, d, n_vars=m, eps=EPS)

            if status == "none":
                print("   Система НЕ имеет решений -> план НЕ оптимален.")
                output = sys.stdout.getvalue()
                sys.stdout = old_stdout
                self.simplex_output.insert('1.0', output)
                self.simplex_output.see('1.0')
                self.status_bar.config(text="Проверка плана завершена")
                return

            if status == "infinite":
                print(
                    f"   Система имеет бесконечно много решений (rank={rank} < {m}) -> по алгоритму считаем, что план НЕ оптимален.")
                output = sys.stdout.getvalue()
                sys.stdout = old_stdout
                self.simplex_output.insert('1.0', output)
                self.simplex_output.see('1.0')
                self.status_bar.config(text="Проверка плана завершена")
                return

            print("   Система имеет единственное решение.")
            for i, val in enumerate(y, 1):
                print(f"     y{i} = {fmt(val)}")

            # 5) проверяем y во всех ограничениях двойственной задачи: A^T y >= c и y >= 0
            print("\n5) Проверяем двойственные ограничения и неотрицательность y:")
            dual_ok = True

            for i, yi in enumerate(y):
                if yi < -EPS:
                    dual_ok = False
                    print(f"  y{i + 1} = {fmt(yi)} < 0  (НАРУШЕНО)")
                else:
                    print(f"  y{i + 1} = {fmt(yi)} >= 0  (выполнено)")

            for j in range(num_vars):
                lhs = sum(A_leq[i][j] * y[i] for i in range(m)) if m else 0.0
                if lhs + EPS >= c[j]:
                    print(f"  Двойственное ограничение для x{j + 1}: {fmt(lhs)} >= {fmt(c[j])}  (выполнено)")
                else:
                    dual_ok = False
                    print(f"  Двойственное ограничение для x{j + 1}: {fmt(lhs)} >= {fmt(c[j])}  (НАРУШЕНО)")

            fx = sum(c[j] * plan[j] for j in range(num_vars))
            gy = sum(b_leq[i] * y[i] for i in range(m)) if m else 0.0


            print("\nИТОГ:")
            if dual_ok:
                print("  Двойственные ограничения выполняются.")
                print("  Значит найденный y является допустимым планом двойственной задачи.")
                print("  По алгоритму: исходный план x является оптимальным для прямой задачи.")
            else:
                print("  Двойственные ограничения НЕ выполняются.")
                print("  Значит исходный план x НЕ является оптимальным.")

            print("=" * 80)

            output = sys.stdout.getvalue()

        except ValueError as e:
            output = sys.stdout.getvalue() + "\n" + "=" * 80 + "\n"
            output += f"ОШИБКА: {str(e)}\n"
            output += "=" * 80 + "\n"

        except Exception as e:
            output = sys.stdout.getvalue() + "\n" + "=" * 80 + "\n"
            output += f"ОШИБКА ВЫПОЛНЕНИЯ: {str(e)}\n"
            output += "=" * 80 + "\n"
            import traceback
            output += "ДЕТАЛИ ОШИБКИ:\n"
            output += traceback.format_exc()

        finally:
            sys.stdout = old_stdout

        self.simplex_output.insert('1.0', output)
        self.simplex_output.see('1.0')
        self.status_bar.config(text="Проверка плана завершена")

    def parse_constraints(self, constraints, num_vars):
        """Парсинг ограничений для получения матрицы A, вектора b и знаков"""
        A = []
        b = []
        signs = []
        
        # Сначала определяем коэффициенты целевой функции
        coeffs_obj, _ = parse_expression(self.objective_var.get())
        c = [0.0] * num_vars
        for idx, val in coeffs_obj.items():
            if idx - 1 < num_vars:
                c[idx - 1] = val
        
        for cons in constraints:
            expr = remove_spaces(cons)
            
            # Определяем знак неравенства
            sign = "="
            if "<=" in expr:
                sign = "<="
                parts = expr.split("<=")
            elif ">=" in expr:
                sign = ">="
                parts = expr.split(">=")
            elif "=" in expr:
                sign = "="
                parts = expr.split("=")
            else:
                # По умолчанию считаем равенством
                sign = "="
                parts = [expr, "0"]
            
            if len(parts) != 2:
                continue
            
            left_part = parts[0]
            right_part = parts[1]
            
            try:
                rhs = float(right_part)
            except:
                rhs = 0.0
            
            # Парсим левую часть
            coeffs, _ = parse_expression(left_part)
            
            # Создаем строку матрицы A
            row = [0.0] * num_vars
            for idx, val in coeffs.items():
                if idx - 1 < num_vars:
                    row[idx - 1] = val
            
            A.append(row)
            b.append(rhs)
            signs.append(sign)
        
        return A, b, signs, c
    
    def solve_simplex(self):
        """Решение задачи линейного программирования"""
        objective = self.objective_var.get().strip()
        constraints_text = self.constraints_text.get('1.0', tk.END).strip()
    
        if not objective:
            messagebox.showerror("Ошибка", "Введите целевую функцию!")
            return
    
        if not constraints_text:
            messagebox.showerror("Ошибка", "Введите ограничения!")
            return
    
        self.status_bar.config(text="Решение задачи...")
    
        constraints = [line.strip() for line in constraints_text.split('\n') if line.strip()]
        self.clear_output(self.simplex_output)
    
        old_stdout = sys.stdout
        sys.stdout = StringIO()
    
        try:
            method = self.method_var.get()
        
            print("=" * 80)
            print(" " * 30 + "РЕШЕНИЕ ЗАДАЧИ ЛИНЕЙНОГО ПРОГРАММИРОВАНИЯ")
            print("=" * 80)
            print(f"\n📋 ИСХОДНЫЕ ДАННЫЕ:")
            print(f"   Целевая функция: {objective}")
            print(f"   Количество ограничений: {len(constraints)}")
            print("\n🔧 ОГРАНИЧЕНИЯ:")
            for i, cons in enumerate(constraints, 1):
                print(f"   {i:2d}. {cons}")
            print("\n" + "=" * 80)
            print("\n⚙️  НАЧАЛО РЕШЕНИЯ...\n")
        
            if method == "simplex":
                print("📊 РЕШЕНИЕ СИМПЛЕКС-МЕТОДОМ")
                print("-" * 80)
                solver = SimplexSolver()
                solver.convert_to_canonical(constraints, objective)
                ok = solver.run()
                if ok:
                    # Теперь выводим все промежуточные шаги
                    print("\n" + "="*80)
                    print(" " * 30 + "ПОЛНАЯ ИСТОРИЯ РЕШЕНИЯ")
                    print("="*80)
                    solver.print_solution()
        
            elif method == "dual":
                print("📊 РЕШЕНИЕ ДВОЙСТВЕННЫМ СИМПЛЕКС-МЕТОДОМ")
                print("-" * 80)
                solver = DualSimplexSolver()
                solver.convert_to_canonical(constraints, objective)
                ok = solver.run()
                if ok:
                    print("\n" + "="*80)
                    print(" " * 30 + "РЕЗУЛЬТАТЫ РЕШЕНИЯ")
                    print("="*80)
                    solver.print_solution()
        
            elif method == "both":
                print("📊 РЕШЕНИЕ ПРЯМОЙ И ДВОЙСТВЕННОЙ ЗАДАЧИ")
                print("-" * 80)
                solver = SimplexSolver()
                solver.convert_to_canonical(constraints, objective)
                ok = solver.run()
                if ok:
                    # Решение прямой задачи
                    print("\n" + "="*80)
                    print(" " * 25 + "РЕШЕНИЕ ПРЯМОЙ ЗАДАЧИ")
                    print("="*80)
                    solver.print_solution()
                
                    # Построение и решение двойственной задачи
                    print("\n" + "="*80)
                    print(" " * 25 + "РЕШЕНИЕ ДВОЙСТВЕННОЙ ЗАДАЧИ")
                    print("="*80)
                
                    solver.build_dual_problem()
                    dual_solution = solver.solve_dual_from_complementary_slackness()
                
                    if dual_solution:
                    # Проверка теоремы двойственности
                        print("\n📊 ПРОВЕРКА ТЕОРЕМЫ ДВОЙСТВЕННОСТИ:")
                        print("-" * 60)
                    
                    # Вычисляем значение целевой функции прямой задачи
                        primal_value = 0.0
                        for i in range(solver.num_variables):
                            coeff = solver.obj[i] if i < len(solver.obj) else 0.0
                            if solver.was_minimization:
                                coeff = -coeff
                            primal_value += coeff * (solver.solution[i] if i < len(solver.solution) else 0.0)
                    
                    # Вычисляем значение целевой функции двойственной задачи
                        dual_value = 0.0
                        for i in range(len(solver.original_b)):
                            if i < len(dual_solution):
                                dual_value += solver.original_b[i] * dual_solution[i]
                    
                        print(f"   Значение прямой задачи:   {primal_value:.6f}")
                        print(f"   Значение двойственной:     {dual_value:.6f}")
                    
                        if abs(primal_value - dual_value) < EPS:
                            print("   ✅ Теорема двойственности выполняется: f* = g*")
                        else:
                            print(f"   ❌ Теорема двойственности НЕ выполняется: разница = {abs(primal_value - dual_value):.6f}")
                    else:
                        print("   ❌ Не удалось найти решение двойственной задачи")
        
            print("\n" + "=" * 80)
            print("✅ РЕШЕНИЕ ЗАВЕРШЕНО")
            print("=" * 80)
        
            output = sys.stdout.getvalue()
        
        except Exception as e:
            output = sys.stdout.getvalue() + "\n" + "=" * 80 + "\n"
            output += "❌ ОШИБКА ВЫПОЛНЕНИЯ:\n"
            output += f"   {str(e)}\n"
            output += "=" * 80 + "\n"
            import traceback
            output += "🔍 ДЕТАЛИ ОШИБКИ:\n"
            output += traceback.format_exc()
    
        finally:
            sys.stdout = old_stdout
    
        self.simplex_output.insert('1.0', output)
        self.simplex_output.see('1.0')
        self.status_bar.config(text="Решение завершено")
    
        if "❌ ОШИБКА" not in output:
            messagebox.showinfo("Успешно", "Задача успешно решена!")
            
    def clear_simplex_input(self):
        """Очистка полей ввода симплекс-метода"""
        self.objective_var.set("")
        self.constraints_text.delete('1.0', tk.END)
        self.plan_var.set("")
        self.clear_output(self.simplex_output)
        self.status_bar.config(text="Поля очищены")
    
    def clear_output(self, text_widget):
        """Очистка текстового поля"""
        text_widget.delete('1.0', tk.END)
    
    def copy_simplex_output(self):
        """Копирование результатов в буфер обмена"""
        text = self.simplex_output.get('1.0', tk.END)
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_bar.config(text="Результаты скопированы в буфер обмена")
        messagebox.showinfo("Копирование", "Результаты успешно скопированы!")
    
    def save_output(self, text_widget):
        """Сохранение результатов в файл"""
        text = text_widget.get('1.0', tk.END)
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Текстовые файлы", "*.txt"), ("Все файлы", "*.*")],
            title="Сохранить результаты"
        )
        
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                self.status_bar.config(text=f"Результаты сохранены в: {file_path}")
                messagebox.showinfo("Сохранение", f"Результаты успешно сохранены!")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить файл:\n{str(e)}")
                self.status_bar.config(text="Ошибка сохранения файла")

# ============ ЗАПУСК ПРИЛОЖЕНИЯ ============
if __name__ == "__main__":
    root = tk.Tk()
    
    # Стили для кнопок
    style = ttk.Style()
    style.configure("Big.TButton", font=('Arial', 12, 'bold'), padding=10)
    style.configure("Warning.TButton", font=('Arial', 10, 'bold'), foreground='red')
    style.configure("Check.TButton", font=('Arial', 10, 'bold'), background='lightblue', foreground='black')
    
    app = SimplexGUI(root)
    root.mainloop()