/**
 * chart.js – a tiny live line chart (no libraries) for training metrics.
 * Draws loss (red), accuracy (blue) and validation accuracy (green) per epoch.
 */
const TrainingChart = (() => {
  const COLORS = { loss: "#d93025", acc: "#1a73e8", val_acc: "#188038" };
  const PAD = { l: 52, r: 16, t: 16, b: 34 };
  let canvas, ctx, history, totalEpochs;

  function init(el) {
    canvas = el;
    ctx = canvas.getContext("2d");
    reset(50);
  }

  function reset(epochs) {
    history = { loss: [], acc: [], val_acc: [] };
    totalEpochs = epochs;
    draw();
  }

  /** Add one epoch of metrics and redraw. */
  function push(logs) {
    history.loss.push(logs.loss);
    history.acc.push(logs.acc ?? logs.accuracy);
    const v = logs.val_acc ?? logs.val_accuracy;
    if (v !== undefined) history.val_acc.push(v);
    draw();
  }

  function draw() {
    const W = canvas.width, H = canvas.height;
    const pw = W - PAD.l - PAD.r, ph = H - PAD.t - PAD.b;
    ctx.clearRect(0, 0, W, H);

    // Y axis is 0..max(1, max loss) so accuracy (0..1) and loss share one scale
    const maxY = Math.max(1, ...history.loss);
    const x = (i) => PAD.l + (totalEpochs <= 1 ? 0 : (i / (totalEpochs - 1)) * pw);
    const y = (v) => PAD.t + ph - (v / maxY) * ph;

    // grid + labels
    ctx.font = "19px Segoe UI, system-ui, sans-serif";
    ctx.fillStyle = "#8a91a3";
    ctx.strokeStyle = "#e6e9f0";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const v = (maxY * i) / 4, yy = y(v);
      ctx.beginPath(); ctx.moveTo(PAD.l, yy); ctx.lineTo(W - PAD.r, yy); ctx.stroke();
      ctx.fillText(v.toFixed(maxY > 2 ? 1 : 2), 4, yy + 4);
    }
    ctx.fillText("epoch 1", PAD.l, H - 6);
    const lastLbl = `epoch ${totalEpochs}`;
    ctx.fillText(lastLbl, W - PAD.r - ctx.measureText(lastLbl).width, H - 6);

    // lines
    for (const key of ["loss", "acc", "val_acc"]) {
      const data = history[key];
      if (!data.length) continue;
      ctx.strokeStyle = COLORS[key];
      ctx.lineWidth = 4;
      ctx.lineJoin = "round";
      ctx.beginPath();
      data.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
      ctx.stroke();
      // highlight the newest point
      const i = data.length - 1;
      ctx.fillStyle = COLORS[key];
      ctx.beginPath(); ctx.arc(x(i), y(data[i]), 6, 0, Math.PI * 2); ctx.fill();
    }

    if (!history.loss.length) {
      ctx.fillStyle = "#a0a7b8";
      ctx.font = "22px Segoe UI, system-ui, sans-serif";
      const msg = "Training curves appear here";
      ctx.fillText(msg, (W - ctx.measureText(msg).width) / 2, H / 2);
    }
  }

  return { init, reset, push };
})();
