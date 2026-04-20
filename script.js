const means = [
  12.971478584642,
  2.339999906620625,
  2.3648591578846245,
  19.625352087155193,
  99.63380281690141,
  1.9853521253861173
];

const scales = [
  0.7996900418576889,
  1.0974002596454397,
  0.26743364418186366,
  3.3689225435140764,
  14.884758663416788,
  0.9485939747166536
];

const classes = ["class_0", "class_1", "class_2"];

let session = null;

async function loadModel() {
  if (!session) {
    session = await ort.InferenceSession.create("./wine_mlp.onnx");
  }
}

function standardize(values) {
  return values.map((v, i) => (v - means[i]) / scales[i]);
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = logits.map(x => Math.exp(x - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sum);
}

async function predict() {
  await loadModel();

  const values = [
    parseFloat(document.getElementById("alcohol").value),
    parseFloat(document.getElementById("malic_acid").value),
    parseFloat(document.getElementById("ash").value),
    parseFloat(document.getElementById("alcalinity_of_ash").value),
    parseFloat(document.getElementById("magnesium").value),
    parseFloat(document.getElementById("flavanoids").value)
  ];

  if (values.some(v => Number.isNaN(v))) {
    document.getElementById("result").innerText = "Please enter all six values.";
    return;
  }

  const normalized = standardize(values);
  const inputTensor = new ort.Tensor("float32", Float32Array.from(normalized), [1, 6]);

  const output = await session.run({ input: inputTensor });
  const logits = Array.from(output.output.data);
  const probs = softmax(logits);

  let bestIndex = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestIndex]) {
      bestIndex = i;
    }
  }

  document.getElementById("result").innerText =
    `Prediction: ${classes[bestIndex]} | Confidence: ${(probs[bestIndex] * 100).toFixed(2)}%`;
}