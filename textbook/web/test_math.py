"""Regression checks for the equation formats used in the original notes."""
import unittest
from xml.etree import ElementTree as ET

from build import markdown_engine


MATH = "{http://www.w3.org/1998/Math/MathML}"


def render(source):
    return ET.fromstring("<div>" + markdown_engine().render(source) + "</div>")


class EquationRendering(unittest.TestCase):
    def test_display_derivation_interrupts_a_paragraph(self):
        page = render(r"""先计算概率。
$$
p = \frac{a}{b} \\
q = p^2
$$
然后继续阅读。""")
        equation = page.find(f".//{MATH}math")
        self.assertEqual(equation.get("display"), "block")
        self.assertEqual(equation.find(f".//{MATH}mtable").get("displaystyle"), "true")
        self.assertEqual(len(equation.findall(f".//{MATH}mtr")), 2)
        self.assertIsNotNone(equation.find(f".//{MATH}mfrac"))
        self.assertIsNotNone(equation.find(f".//{MATH}msup"))

    def test_matrix_with_subscripts_and_inline_math(self):
        page = render(r"""行内公式 $x_i$ 和 \(x^2\)。
\[
\begin{bmatrix}1 & 2 \\ 0 & 1\end{bmatrix}
\]
""")
        equations = page.findall(f".//{MATH}math")
        self.assertEqual([node.get("display") for node in equations], ["inline", "inline", "block"])
        self.assertIsNotNone(equations[0].find(f".//{MATH}msub"))
        rows = equations[-1].findall(f".//{MATH}mtr")
        self.assertEqual([len(row.findall(f"{MATH}mtd")) for row in rows], [2, 2])

    def test_code_and_literal_tensor_indices_are_preserved(self):
        page = render(r"""下标示例 \[2,1\]，代码 `$x_i$`。
```python
print("$30")
```
""")
        self.assertEqual(page.findall(f".//{MATH}math"), [])
        self.assertIn("[2,1]", "".join(page.itertext()))
        self.assertIn('print("$30")', "".join(page.find(".//pre").itertext()))

    def test_math_relations_and_limits_preserve_text(self):
        page = render(r"""导数 $\lim_{x->0}f(x)$，代码 `x!=0`。
$$
\lim_{x→0} f(x) + \frac{\lim_{y->0}y}{2}
$$
$P(B)!=0,\; a<=b,\; c>=d,\; e<-f,\; \text{a->b != c}$
""")
        equations = page.findall(f".//{MATH}math")
        conditions = equations[0].findall(f".//{MATH}munder") + equations[1].findall(f".//{MATH}munder")
        self.assertEqual(len(conditions), 3)
        for condition in conditions:
            self.assertEqual(condition[0].get("movablelimits"), "true")
            self.assertEqual(condition[1].find(f".//{MATH}mo").text, "→")
        self.assertIsNotNone(equations[1].find(f".//{MATH}mfrac//{MATH}munder"))
        relations = {operator.text for operator in equations[2].iter(f"{MATH}mo")}
        self.assertTrue({"≠", "≤", "≥", "←"}.issubset(relations))
        self.assertEqual(equations[2].find(f".//{MATH}mtext").text.replace("\xa0", " "), "a->b != c")
        self.assertEqual(page.find(".//code").text, "x!=0")
