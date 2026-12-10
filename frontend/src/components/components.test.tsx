import { render, screen } from "@testing-library/react";
import HighlightedText from "./HighlightedText";
import ImageResultView from "./ImageResultView";
import type { ImageResult } from "../api";
import { percent } from "../format";

const base: ImageResult = {
  status: "ok",
  decision: "HCC",
  p_hcc: 0.87,
  threshold: 0.362,
  colored_fraction: 0,
  warning: null,
  note: "",
  explanation: ["The model estimates an 87% probability."],
  caveats: ["Research prototype."],
  model: "CV C2",
};

test("highlights evidence spans in the report", () => {
  render(<HighlightedText text="The liver shows two lesions." highlights={[{ start: 16, end: 19 }]} />);
  expect(screen.getByText("two").tagName).toBe("MARK");
});

test("ignores out-of-range and overlapping spans", () => {
  const { container } = render(
    <HighlightedText text="abcdef" highlights={[{ start: 0, end: 3 }, { start: 2, end: 4 }, { start: 5, end: 99 }]} />,
  );
  expect(container.querySelectorAll("mark")).toHaveLength(1);
  expect(container.textContent).toBe("abcdef");
});

test("shows the decision, probability, explanation and caveats", () => {
  const { container } = render(<ImageResultView result={base} />);
  expect(container.querySelector(".decision")).toHaveTextContent("HCC");
  expect(screen.getByText("87%")).toBeInTheDocument();
  expect(screen.getByRole("img", { name: /threshold 36%/ })).toBeInTheDocument();
  expect(screen.getByText("Research prototype.")).toBeInTheDocument();
});

test("a rejected image shows the warning and no class", () => {
  render(<ImageResultView result={{ ...base, status: "rejected", decision: null, p_hcc: null, warning: "Colored frame" }} />);
  expect(screen.getByText("Image rejected")).toBeInTheDocument();
  expect(screen.getByText("Colored frame")).toBeInTheDocument();
  expect(screen.queryByText("HCC")).not.toBeInTheDocument();
});

test("percent formats the extremes", () => {
  expect(percent(0.002)).toBe("<1%");
  expect(percent(0.999)).toBe(">99%");
  expect(percent(0.362)).toBe("36%");
});
