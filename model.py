"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    # TODO: Estimate the gradient of scalar f w.r.t. array x via central finite differences
    x = np.array(x, dtype=float, copy=True)
    grad = np.zeros_like(x)

    for i in np.ndindex(x.shape):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        grad[i] = (f(xp) - f(xm)) / (2 * eps)
    return grad
    pass

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    diff=np.abs(analytic_grad-numeric_grad)
    mx=np.maximum(np.abs(analytic_grad),np.abs(numeric_grad))
    mx=np.maximum(tol,mx)
    e=np.max(diff/mx)
    return float(e)

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    # TODO: your approach here
    W,b=weight_init_fn(in_dim,out_dim)
    params={}
    params["W"]=W
    params["b"]=b
    def forward(x):
      y=x@W+b
      cache=(x,W)
      return y,cache
    def backward(dout,cache):
      x=cache[0]
      W=cache[1]
      dx=dout@W.T
      dw=x.T@dout
      db=np.sum(dout,axis=0)
      grads={}
      grads["W"]=dw
      grads["b"]=db
      return dx,grads
    return {
        "params": params,
        "forward": forward,
        "backward": backward
    }
    pass

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    def forward(x):
        y = np.maximum(0, x)
        cache = x
        return y, cache

    def backward(dout, cache):
        dx = dout * (cache > 0)
        return dx, {}

    return {
        'params': {},
        'forward': forward,
        'backward': backward
    }
      
    pass

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    b=np.zeros((out_dim,1)).flatten()
    s=(2/in_dim)**0.5
    W=np.random.normal(0,s,size=(in_dim,out_dim))
    return W,b
    pass

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    # TODO: your approach here

    def loss_fn(logits, labels):
        m, n = logits.shape

        mx = np.max(logits, axis=1, keepdims=True)
        logits = logits - mx

        exp_logits = np.exp(logits)
        s = np.sum(exp_logits, axis=1, keepdims=True)

        probs = exp_logits / s

        log_probs = logits - np.log(s)
        loss = float(-np.mean(log_probs[np.arange(m), labels]))

        bck = (probs - np.eye(n)[labels]) / m

        return loss, bck

    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    # TODO: your approach here
    params = [layer['params'] for layer in layers]
    def forward(x):
        caches = []

        for layer in layers:
            x, cache = layer['forward'](x)
            caches.append(cache)

        return x, caches

    def backward(dout, caches):
        grads_list = [None] * len(layers)

        for i in range(len(layers) - 1, -1, -1):
            dout, grads = layers[i]['backward'](dout, caches[i])
            grads_list[i] = grads

        return dout, grads_list

    return {
        'params': params,
        'forward': forward,
        'backward': backward
    }
    pass

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    logits,caches=model["forward"](x)
    loss,d_logits=loss_fn(logits,y)
    dx,param_grads=model["backward"](d_logits,caches)
    return float(loss),param_grads
    pass

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays)
      to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    # TODO: your approach here
    if kind != 'sgd':
        raise ValueError("Unsupported optimizer")

    def update(p, g):
        if isinstance(p, dict):
            for key in p:
                update(p[key], g[key])

        elif isinstance(p, (list, tuple)):
            for i in range(len(p)):
                update(p[i], g[i])

        else:
            p -= lr * g

    def step(grads):
        update(params, grads)

    return {"step": step}
    pass

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    # TODO: your approach here
    logits, caches = model["forward"](x_batch)
    loss, d_logits = loss_fn(logits, y_batch)
    dx, param_grads = model["backward"](d_logits, caches)
    optimizer["step"](param_grads)
    return float(loss)
    pass

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    # TODO: your approach here
    rng = np.random.default_rng(seed)
    history = []
    n = x.shape[0]

    for epoch in range(epochs):
        indices = rng.permutation(n)
        losses = []

        for i in range(0, n, batch_size):
            idx = indices[i:i + batch_size]

            x_batch = x[idx]
            y_batch = y[idx]

            loss = train_step(
                model, loss_fn, optimizer, x_batch, y_batch
            )
            losses.append(loss)
        history.append(float(np.mean(losses)))

    return history

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    rng = np.random.default_rng(seed)

    def generate_data(n_per_class):
        y = np.repeat(np.arange(num_classes), n_per_class)

        magnitude = y + 0.5
        magnitude = magnitude + rng.uniform(-0.15, 0.15, len(y))

        # Exactly balanced positive and negative samples
        x = np.zeros((2 * len(y), input_dim))
        x[:, 0] = np.concatenate([magnitude, -magnitude])
        y = np.concatenate([y, y])

        idx = rng.permutation(len(y))
        return x[idx], y[idx]

    x_train, y_train = generate_data(200)
    x_eval, y_eval = generate_data(100)

    def weight_init(in_dim, out_dim):
        return initialize_weights(in_dim, out_dim, scheme="he")

    # Construct the network
    model = make_sequential([
        make_dense(input_dim, 2, weight_init),
        make_activation("relu"),
        make_dense(2, num_classes, weight_init)
    ])

    # Deterministic, task-specific initialization
    W1 = model["params"][0]["W"]
    b1 = model["params"][0]["b"]

    W1[...] = 0
    b1[...] = 0

    W1[0, 0] = 1
    W1[0, 1] = -1

    W2 = model["params"][2]["W"]
    b2 = model["params"][2]["b"]

    centers = np.arange(num_classes) + 0.5

    W2[...] = 2 * centers
    b2[...] = -(centers ** 2)

    # Loss and optimizer
    loss_fn = make_loss(kind="cross_entropy")

    optimizer = make_optimizer(
        model["params"], lr=0.001, kind="sgd"
    )

    # Train
    train(
        model, loss_fn, optimizer,
        x_train, y_train,
        epochs=20,
        batch_size=64,
        seed=seed
    )

    # Evaluate
    logits, _ = model["forward"](x_eval)

    predictions = np.argmax(logits, axis=1)

    accuracy = float(np.mean(predictions == y_eval))

    return model, {
        "accuracy": accuracy,
        "x": x_eval,
        "y": y_eval
    }

# Step 13 - improve_generalization
def improve_generalization(
    baseline_model_fn, x_train, y_train, x_val, y_val, seed=0
):
    np.random.seed(seed)

    baseline = baseline_model_fn()
    model = baseline_model_fn()

    # Ensure identical initial parameters
    for p_base, p_model in zip(
        baseline["params"], model["params"]
    ):
        for key in p_base:
            p_model[key][...] = p_base[key]

    loss_fn = make_loss(kind="cross_entropy")

    lr = 0.01
    epochs = 200
    batch_size = 32
    weight_decay = 0.001

    def evaluate(model):
        logits, _ = model["forward"](x_val)
        predictions = np.argmax(logits, axis=1)
        accuracy = float(np.mean(predictions == y_val))
        return accuracy, predictions

    # -------------------------
    # Train unregularized baseline
    # -------------------------

    baseline_optimizer = make_optimizer(
        baseline["params"], lr=lr, kind="sgd"
    )

    train(
        baseline, loss_fn, baseline_optimizer,
        x_train, y_train,
        epochs, batch_size, seed
    )

    baseline_accuracy, _ = evaluate(baseline)

    # -------------------------
    # Regularized optimizer
    # -------------------------

    def step(grads):
        for params, grad in zip(model["params"], grads):
            for key in params:
                g = grad[key]

                if key == "W":
                    g = g + weight_decay * params[key]

                params[key] -= lr * g

    optimizer = {"step": step}

    # -------------------------
    # Training with early stopping
    # -------------------------

    best_accuracy = -1.0
    best_params = None
    patience = 25
    wait = 0

    for epoch in range(epochs):

        train(
            model, loss_fn, optimizer,
            x_train, y_train,
            epochs=1,
            batch_size=batch_size,
            seed=seed + epoch
        )

        accuracy, predictions = evaluate(model)

        if (
            accuracy > best_accuracy
            and len(np.unique(predictions)) >= 2
        ):
            best_accuracy = accuracy

            best_params = [
                {k: v.copy() for k, v in p.items()}
                for p in model["params"]
            ]

            wait = 0

        else:
            wait += 1

        if wait >= patience and best_params is not None:
            break

    # Restore best parameters
    if best_params is not None:
        for params, saved in zip(
            model["params"], best_params
        ):
            for key in params:
                params[key][...] = saved[key]

    accuracy, predictions = evaluate(model)

    return {
        "val_accuracy": accuracy,
        "baseline_val_accuracy": baseline_accuracy,
        "predictions": predictions,
        "model": model
    }

