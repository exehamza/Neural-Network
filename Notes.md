# Cost Intuition

When you first use a machine for machine learning, the predictions it makes are utter trash. So we “punish” the model just like how we “punish” a child by telling them that they’re wrong. But for machines, we take it one step further — we tell them _how_ wrong they are, which we call the **cost** of the model.

Let’s say we train a model to classify cats and dogs, and we test it by giving three images of dogs. It instead classifies all of them as cats.

It got 0/3 right, so it obviously did pretty bad. But 1/3 is a better a score than 0/3, and 2/3 even more so. We can quantify the rate of errors through cost, with a basic implementation as follows:

> $$Cost = \frac{\text{Number of Errors}}{\text{Number of Total Predictions}}$$


So in the case of our super trash model, out of 3 predictions it made 3 wrong guesses, so the cost = 3/3 = 1, which is the highest cost for the model.

**All machine learning consists of is trying to minimize this cost metric as much as possible.** A cost of 0 means we get 0 wrong predictions out of a total 3 predictions (0/3), which makes our model get everything right.

> But how do we actually minimize this cost? That’s where the complicated math comes in, and we’ll learn that soon

Neural networks are trying to copy what the human brain does in hopes of creating artificial intelligence on par with that of humanity.

A human brain has 100 billion neurons, so a machine model of the human brain (a neural network) will have 100 billion computing thingies, which we’ll call **parameters** for simplicity.

If the cost is a measure of how poorly a model is doing, then it needs the output of the model first, which needs the 100 billion parameters to compute the final output. This makes the cost a behemoth (huge) of a function, taking in 100 billion variables and outputting a single number.

> Can you even minimize let alone understand a function of that size? Can you minimize the cost by hand?

# Matrices

When you have to crunch several hundreds of numbers together (as you often have to do in machine learning), matrices are the key to making everything comprehensible.

For example, how would you represent (2 * 1) + (3 * 5) + (2 * 2) concisely? Like so:

![[Notes-2026-12-22.png|317]]

## Transposition

Transposition is a simple concept. You transpose a matrix by just switching around its rows and columns.

In the below example, we transpose a 3 x 2 matrix into a 2 x 3 matrix. The “T” symbol just means we are transposing the matrix.

![[Notes-2026-12-22-1.png|360]]

The first column of the matrix becomes the first row in the new transposed matrix.

The second column of the matrix becomes the second row in the new transposed matrix, and this pattern continues.

Why is transposition important? Because it lets us multiply two matrices together that we otherwise couldn’t have.

Let's take the following example:

![[Notes-2026-12-22-2.png|517]]
2x2 times a 3x2 matrix is impossible

But what if we transpose that 3 x 2 matrix into a 2 x 3 matrix?

![[Notes-2026-12-22-3.png|473]]

Transposition allows us to multiply two matrices together without changing the order (which as you learned before, order matters).

Matrix transposition also gives us great flexibility in matrix multiplication according to this law:

This is known as Law of Transposition:

![[Notes-2026-12-22-4.png|331]]

# Derivatives

## Calculating Derivatives: Summation

How would we find f’(x) for this?

![[Notes-2026-12-22-5.png|319]]

You could just do the sum first and then take the derivative, which would get you f(x) = 10x, which makes f’(x) = 10. Let’s think a bit smarter.

Since the summation just sums up all the terms, we can just use the derivative sum rule to take the derivative of all the individual parts of those sums, _and then_ sum them all up.

So the first step is to find the derivative of x, which is 1. Then we just sum up those ones.

![[Notes-2026-12-22-6.png|350]]

##  Calculating derivatives: Chain rule

We can rewrite the chain rule as follows:

![[Notes-2026-12-22-7.png|420]]


## Calculating derivatives: Special derivatives

If f(x) = ln(x), which is the natural log, then f'(x) = 1/x.
If f(x) = e^x, then f’(x) = e^x.

# Partial Derivatives

If we have a function that lives in three dimensions like z = 2x + 3y, how can we find the slope of that? Trick question — you can’t.

You can get the derivative of a multidimensional function with respect to one variable at a time, treating all other variables as constants.

This is called a **partial derivative**, where we treat only one variable in a multivariable equation as an actual variable, and everything else as a constant.

If a function f takes in two variables x and y, like f(x, y), we can represent the partial derivative of f with respect to x as ∂f/∂x (pronounced “del f del x”).

How can we calculate ∂f/∂x if f(x, y) = 2x + 3y?

1. Since we are trying to find the partial derivative of f with respect to x, we treat x as a variable and y as a const.
2. What is the derivative of 2x while treating x as a variable? It’s just 2.
3. What is the derivative of 3y while treating y as a constant? Well 3 times a constant is still a constant, and the derivative of any constant is equal to 0.
4. We arrive at ∂f/∂x = 2 + 0 = 2

Let’s try to find ∂f/∂y if f(x, y) = 2x + 3y.

1. Treat y as the variable here and x as the constant.
2. ∂f/∂y = 0 + 3 = 3.

## Gradient Descent

The intuition behind partial derivatives is to think about how a single variable in a multidimensional function affects the output of that function. ∂f/∂x asks, “if I only change x and keep all other variables constant, how does that change in x affect the output of my function f?”.

What if I could find the partial derivative of my machine learning model’s cost with respect to a single variable? Then I could tweak that variable accordingly to minimize the cost as much as possible.

Partial derivatives allow us to find how any variable affects the cost of a model and tweak it accordingly to make the cost smaller or larger at our will.

If ∂f/∂x is positive, like say ∂f/∂x = 2, then it translates to, “if x increases by some small value, then the function f increases by that small value times 2.”

If ∂f/∂x is negative, like say ∂f/∂x = -2, then it translates to, “if x increases by some small value, then the function f _decreases_ by that small value times 2.”

Let’s say the cost function of the model has some variable/parameter called w. If ∂C/∂w is positive, that means if w increases, then the cost C also increases. So let’s do something smart — let’s decrease the value of w. If w decreases, then so will C.

This is the heart of machine learning — **gradient descent**. Let’s say that our cost function C has 1000 variables, named w_1, w_2, etc., making it a whopping 1000-dimensional function. We notate C as C(w_1, w_2, …, w_n)

The gradient of C is denoted as ∇C, which is just the collection of all the partial derivatives of C with respect to each one of its 1000 variables:

![[Notes-2026-12-22-8.png|680]]

It’s just a vector. The partial derivative of cost with respect to its first variable, ∂C/∂w_1 becomes the first entry, and then so on until ∂C/∂w_1000.

The gradient gives us mastery over the once beastly cost function — we now know how tweaking each variable changes the cost function. You now have a thousand dials to tweak at your will, allowing you to omnisciently change the cost.

If a machine learning model has ∇C, it knows exactly how each dial changes the cost and how much to turn each of them.

For example, if ∂C/∂w_1 = 1 and ∂C/∂w_2 = 9, then we can see that ∂C/∂w_2 has a bigger effect on the cost function. You increase the variable w_2 by 1 unit, and the cost C will increase by 9!

Thus the knob ∂C/∂w_2 gives us the biggest bang for our buck in terms of changing the cost.

## Chain rule with Partial Derivatives

Chain rule with partial derivatives builds on the normal chain rule idea.

Let’s say we have a function v = 3x + 4y, x = 3a², and y = 4b². How can I get ∂v/∂a or ∂v/∂b if I’m dealing with composed functions nested within each other?

We can try substituting in x in terms of a and y in terms of b to directly calculate ∂v/∂a and ∂v/∂b, but what if v was more complicated, like 3x⁵+4y²?

Then substituting in x = 3a² and y = 4b² into v, we would end up with v = 9a¹⁰ + 64b⁴, which is a lot more messier than working with each equation separately.

The chain rule simplifies calculations with complex algebraic expressions by tackling them piecemeal.

The function v is made up of the variables x and y, and x is made up of a, and y is made up of b. This tree is the single most helpful diagram to draw out before computing any partial derivatives.

If we want to find ∂v/∂a, we need to travel from v to x, giving us ∂v/∂x, and then from x to a, giving me ∂x/∂a. We then multiply them together to create the chain rule:

![[Notes-2026-12-22-9.png|412]]


# The Perceptron Model

A neural network is roughly modeled after a human neuron. A neuron takes in an input, does something, and returns an output.

Neurons connect to other neurons, which in turn feed input to even more neurons.

So following that biological intuition, we represent networks as a collection of a bunch of **nodes**.

- Each node has a numeric value.
- We connect nodes to other nodes using **weights**, which work as multipliers to values.

![meow](./Attachments/Notes-2026-12-22-10.png)

In this first layer, we have two nodes. We observe three things:

- The first node’s value = 3 and the second node’s value = 2.
- The first node has a weight = 4 connecting it to the node in the second layer.
- The second node has a weight = 8 connecting it to the node in the second layer.

For the node in the 2nd layer, how did we know that the value was 28?

To get the value of a node that is being connected to from nodes in the previous layer, we basically sum up the node value times the connecting weight, for all nodes connecting to that node.

1. First node has value 3, with weight 4. Multiply the node and weight value together, and the product is 12.
2. Second node has value 2, with weight 8. Multiply the node and weight value together, and the product is 16.
3. Add these two products together, and you get 12 + 16 = 28.

Does it look familiar? It’s a dot product between the values of a node and the weights connecting them to a node in the next layer:

![[Notes-2026-12-22-11.png|508]]

So a layer in a network has four rules:

1. Each node in a layer must connect to every single other node in the next layer using connections called **weights**.
2. Every weight has a predetermined value that we choose randomly. We don’t know the values of nodes.
3. Only the first layer of nodes starts out having values, usually called the **input layer.**
4. Every other layer of nodes gets calculated based on the previous layer and weights connecting them.

> TLDR: we choose the weights for each layer and the inputs to the network, and from those two things we can calculate the values of all nodes in the network.

## Biases

A bias is a number added to a node’s value at the end of the weight dot product calculation. Here are the two rules for using biases:

- We apply biases to each node except for the nodes in the input layer.
- Every node (besides those in the input layer) has their own randomly assigned bias of our choosing.

A bias is important because if each of our weights were 0, then the resulting neuron values for the second layer would always be 0. The 0 would propagate throughout each layer, until the entire network just computes 0.

A bias avoids that by adding a value at the end of each neuron calculation, unaffected by multiplication with 0.

So here are the rules of biases:

1. Each node has its own randomly assigned bias value, except for nodes in the input layer.
2. Biases are added the value of a node after the weight multiplication thing.

## Neural Network

Weights and biases are the **dials** we can control to get a desired output.

We don’t have control over the first layer since that is the raw input, and we don’t have control over any nodes in the network since those are always determined by the node values in the layer before it.

The only stuff we can control are those weights and biases, the dials that only our computer has the power and speed to operate.

Once a neural network runs some input through its network, we decide how bad the network did by mathematically designing some cost function that quantifies the difference between network’s output and the expected, correct output:

- If the cost is low for a test input, the network is good.
- If the cost is high for a test input, the network is bad.

The computer knows every single number in a network: all the inputs, weights, and biases that led to the output. We can then use calculus to see how much each weight and bias contributed to that bad output.

This allows us to update each weight and bias precisely as to reduce the cost.

So our neural network will compute a cost function C that includes all those weights and biases, and it can learn how to update those weights and biases accordingly to minimize the cost through the gradient ∇C.

# Neural Network Notation

## Layers of a Network

Think of the standard image of a brain: you think of a neurons connecting to other neurons for miles and miles, not a giant wall of neurons linked side by side.

Neural network layers are based on the same premise. We have three types of layers:

- **Input layer:** This is the first layer in a neural network, but it’s also not really a layer. We think of the input layer as the raw _input_ to the model, not actually part of the neural network itself.
- **Hidden layers:** All layers in between the input layer and output layer are called _hidden layers_. As the name implies, we don’t have any intuitive way to describe what they do behind the scenes. We can only interpret what the input layer means — raw input — and what the output layer means —the network’s output. The hidden layers? They’re just pure computation.
- **Output layer:** The last layer is the output layer, which should output the prediction of the network.

![meow](./Attachments/Notes-2026-12-22-13.png)

We can architect a network to solve any problem possible. For example, what if we want to predict if a person is at risk for cardiovascular disease solely based off their weight and height? Here are the numbers:

- **Input layer:** We take in two inputs — a person’s weight and height — so our input layer will have _two_ nodes.
- **Hidden layer:** As many nodes and layers as we want. Sky’s the limit.
- **Output layer:** There are only two possibilities — the person is at risk for cardiovascular disease or not at risk — which means we can encode that with a single probability output. 0 for not at risk, and 1 for at risk. The output layer will then have one node, since we only have to output one number.

When working with layers, it’s essential to number each layer and know how many nodes each layer has.

We count layers starting at the first hidden layer, excluding the input layer (it’s raw input so it doesn’t count).

> However, we will also count the input layer as the 0th layer sometimes, since it makes the math and notation easier. Just understand the convention is to always label the first hidden layer as the 1st layer of the network.

Let's take the following example:

![meow](./Attachments/Notes-2026-12-22-23.png)

In the above network, we have two hidden layers and one output layer, so we have **3** layers total.

We represent the total amount of layers in the network using the variable L, and here L=3.

For counting nodes, we represent the number of nodes in each layer with $n^{(1)}$, where 1 is the layer number. For this, you can optionally include the input layer, which we would represent with 0.

Let’s write out all the layer size notations for $n^{(1)}$ for all layer numbers:

![[Notes-2026-12-22-16.png|680]]

## Weights

We want to find some elegant way to represent the set of weights that connect the current layer (layer 1) to the previous layer (layer 0), but how can we do that? Is there a pattern?

Let’s walk through our thinking:

- Each node in the 0th layer connects to every node in the 1st layer.
- There are three nodes in the 1st layer, so each node in the 0th layer has 3 connections.
- There are 2 nodes in the 0th layer, so we have 3*2 = 6 connections, meaning there are 6 weights total.

We found out how many weights there are in between the 0th and 1st layers, but we can expand that for any layer.

> For any layer $l$, there will always be $n^{(l)} \times{} n^{(l-1)}$ weights connecting layer $l1$ to $l$.

Here l=1, so n^[l] = 3 (number of nodes in layer 1), and n^[l-1] = 2 (number of nodes in layer 0). We get 3*2 = 6 weights, just like before.

![meow](./Attachments/Notes-2026-12-22-18.png)

Here is our goal:

1. **Represent each layer of the network as a matrix** (reshaped from a vector).
2. **Represent each set of weights in between two layers as a matrix.**

We can:

1. Gather the weights from 1st neuron and place them in a vector: [5, 6, 7]
2. Gather the weights from 2nd neuron and place them in a vector: [8, 9, 10]
3. Notice how we can represent the nodes in 0th layer as a 2 x 1 matrix (2 rows, 1 column), which is pretty much the same thing as a vector.
4. Notice how we can represent the nodes in 1st layer as a 3 x 1 matrix (3 rows, 1 column), which is pretty much the same thing as a vector.

Let’s introduce new terminology:

- **Row vector:** A vector with n elements reshaped to be a matrix with a single row, having dimensions 1 × n.
- **Column vector:** A vector with n elements reshaped to be a matrix with a single column, having dimensions n × 1.

By reshaping any layer of nodes to be row vectors and column vectors (which are 2-dimensional matrices) instead of just leaving them as 1D vectors, the math works out in our favor.

After all, why deal with 16 different vectors when you can deal with 2 matrices instead?

So we want to create a matrix multiplication equation that multiplies a 2 x 1 matrix by the matrix of weights and then results in a 3 x 1 matrix.

Let’s try it out:

![[Notes-2026-12-22-19.png|556]]

 Our dimensions are wrong! We can’t multiply a 2 x 1 matrix by a 2 x 3 matrix since the middle dimensions don’t match up.

Let’s try again via the transposing the column vector to be a row vector instead.

![[Notes-2026-12-22-20.png|680]]

Ok, so this works. Notice how we got the exact same answers when we did the dot product manually, but now we have a concise representation of all the node values in the 1st layer.

Although this is a perfectly fine solution (and a lot better than the dot products), we will take it one step further to make building neural networks even easier.

**Let’s transpose the weights matrix and make it the first matrix in the matrix multiplication**.

Remember that if you have two matrices M₁ and M₂ and then you multiply them together, then the law of transposition states the following: (M₁M₂)ᵀ = M₂ᵀ M₁ᵀ.

![[Notes-2026-12-22-21.png|680]]

Now that we represented our weight matrix as a 3 x 2 matrix, we can extrapolate that process for any layer.

- The 0th layer has 2 nodes, and since the 1st layer has 3 nodes, each node in the 0th layer has 3 weight connections.
- We treat the set of weight connections belong to a node in the 0th layer as a vector of size 3, since there are 3 connections.
- There are two nodes in the 0th layer, so we have 2 sets of weights.
- To form the weight matrix, we stack the vectors side by side vertically, so each vector is its own column. This gives us a 3 x 2 matrix.

Now we can describe the dimensions of the weight matrix for any layer `l` connecting the previous layer `l-1`.

> `W^[l]` has dimensions `n^[l] x n^[l-1]` if `n^[l]` is the number of nodes in layer `l` and `n^[l-1]` is the number of numbers in the previous layer `l-1`.

Using the formula, we can find the dimensions of all the wirghts in the network:

![[Notes-2026-12-22-23.png]]

- `W^[1]` : 3 x 2 matrix, derived from dimensions n⁽¹⁾ × n⁽⁰⁾
- `W^[2]` : 3 x 3 matrix, derived from dimensions n⁽²⁾ × n⁽¹⁾
- `W^[3]` : 1 x 3 matrix, derived from dimensions n⁽³⁾ × n⁽²⁾

## Biases

Biases are even simpler than weights. Since each neuron in a layer — except for the input layer — will have a bias, the matrix of biases for a layer will just be the exact same size as a layer itself.

The nodes in the input layer will not have any biases, but every node in the 1st layer will have biases. There are three nodes in the 1st layer, so there are three biases.

Just like how we represented the 1st layer as a 3 x 1 matrix, the biases in the first layer will also be a 3 x 1 matrix.

In general, we follow this rule to find the dimensions of the biases in a layer:

> For any layer `l`, the bias column vector matrix `b^[l]` has dimensions n⁽ˡ⁾ × 1.

We now have all the building blocks we need to understand how neural networks compute an output in the feed-forward process:

# Feed Forward
