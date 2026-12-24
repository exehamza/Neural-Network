# Cost Intuition

When you first use a machine for machine learning, the predictions it makes are utter trash. So we “punish” the model just like how we “punish” a child by telling them that they’re wrong. But for machines, we take it one step further — we tell them _how_ wrong they are, which we call the **cost** of the model.

Let’s say we train a model to classify cats and dogs, and we test it by giving three ./Attachments/images of dogs. It instead classifies all of them as cats.

It got $0/3$ right, so it obviously did pretty bad. But $1/3$ is a better a score than $0/3$, and $2/3$ even more so. We can quantify the rate of errors through cost, with a basic implementation as follows:

$$\text{Cost} = \frac{\text{Number of Errors}}{\text{Number of Total Predictions}}$$

So in the case of our super trash model, out of $3$ predictions it made $3$ wrong guesses, so $\text{Cost} = \frac{3}{3} = 1$, which is the highest cost for the model.

**All machine learning consists of is trying to minimize this cost metric as much as possible.** A cost of $0$ means we get $0$ wrong predictions out of a total $3$ predictions ($0/3$), which makes our model get everything right.

> But how do we actually minimize this cost? That’s where the complicated math comes in, and we’ll learn that soon

Neural networks are trying to copy what the human brain does in hopes of creating artificial intelligence on par with that of humanity.

A human brain has 100 billion neurons, so a machine model of the human brain (a neural network) will have 100 billion computing thingies, which we’ll call **parameters** for simplicity.

If the cost is a measure of how poorly a model is doing, then it needs the output of the model first, which needs the 100 billion parameters to compute the final output. This makes the cost a behemoth (huge) of a function, taking in 100 billion variables and outputting a single number.

> Can you even minimize let alone understand a function of that size? Can you minimize the cost by hand?

# Matrices

When you have to crunch several hundreds of numbers together (as you often have to do in machine learning), matrices are the key to making everything comprehensible.

For example, how would you represent $(2 \cdot 1) + (3 \cdot 5) + (2 \cdot 2)$ concisely? Like so:

$$\begin{bmatrix} 2 & 3 & 2 \end{bmatrix} \cdot \begin{bmatrix} 1 & 5 & 2 \end{bmatrix}$$

## Transposition

Transposition is a simple concept. You transpose a matrix by just switching around its rows and columns.

In the below example, we transpose a $3 \times 2$ matrix into a $2 \times 3$ matrix. The “$T$” symbol just means we are transposing the matrix.

$$\begin{bmatrix} 5 & 6 \\ 7 & 8 \\ 9 & 10 \end{bmatrix}^T = \begin{bmatrix} 5 & 7 & 9 \\ 6 & 8 & 10 \end{bmatrix}$$

The first column of the matrix becomes the first row in the new transposed matrix.

The second column of the matrix becomes the second row in the new transposed matrix, and this pattern continues.

Why is transposition important? Because it lets us multiply two matrices together that we otherwise couldn’t have.

Let's take the following example:

$$\begin{bmatrix} 2 & 3 \\ 1 & 4 \end{bmatrix} \begin{bmatrix} 5 & 6 \\ 7 & 8 \\ 9 & 10 \end{bmatrix} = \text{you just can't do it}$$

$2 \times 2$ times a $3 \times 2$ matrix is impossible

But what if we transpose that $3 \times 2$ matrix into a $2 \times 3$ matrix?

$$\begin{bmatrix} 2 & 3 \\ 1 & 4 \end{bmatrix} \begin{bmatrix} 5 & 7 & 9 \\ 6 & 8 & 10 \end{bmatrix} = \begin{bmatrix} 28 & 38 & 48 \\ 29 & 39 & 49 \end{bmatrix}$$

Transposition allows us to multiply two matrices together without changing the order (which as you learned before, order matters).

Matrix transposition also gives us great flexibility in matrix multiplication according to this law:

This is known as Law of Transposition:

$$(WX)^T = X^T W^T$$

# Derivatives

## Calculating Derivatives: Summation

How would we find $f'(x)$ for this?

$$f(x) = \sum_{i=1}^{10} x$$

You could just do the sum first and then take the derivative, which would get you $f(x) = 10x$, which makes $f'(x) = 10$. Let’s think a bit smarter.

Since the summation just sums up all the terms, we can just use the derivative sum rule to take the derivative of all the individual parts of those sums, _and then_ sum them all up.

So the first step is to find the derivative of $x$, which is $1$. Then we just sum up those ones.

$$f'(x) = \sum_{i=1}^{10} 1 = 10$$

## Calculating derivatives: Chain rule

We can rewrite the chain rule as follows:

$$\frac{d}{dx} f(g(x)) = \frac{df}{dg} \frac{dg}{dx}$$

## Calculating derivatives: Special derivatives

If $f(x) = \ln(x)$, which is the natural log, then $f'(x) = \frac{1}{x}$.

If $f(x) = e^x$, then $f'(x) = e^x$.

# Partial Derivatives

If we have a function that lives in three dimensions like $z = 2x + 3y$, how can we find the slope of that? Trick question — you can’t.

You can get the derivative of a multidimensional function with respect to one variable at a time, treating all other variables as constants.

This is called a **partial derivative**, where we treat only one variable in a multivariable equation as an actual variable, and everything else as a constant.

If a function $f$ takes in two variables $x$ and $y$, like $f(x, y)$, we can represent the partial derivative of $f$ with respect to $x$ as $\frac{\partial f}{\partial x}$ (pronounced “del $f$ del $x$”).

How can we calculate $\frac{\partial f}{\partial x}$ if $f(x, y) = 2x + 3y$?

1. Since we are trying to find the partial derivative of $f$ with respect to $x$, we treat $x$ as a variable and $y$ as a const.
    
2. What is the derivative of $2x$ while treating $x$ as a variable? It’s just $2$.
    
3. What is the derivative of $3y$ while treating $y$ as a constant? Well $3$ times a constant is still a constant, and the derivative of any constant is equal to $0$.
    
4. We arrive at $\frac{\partial f}{\partial x} = 2 + 0 = 2$
    

Let’s try to find $\frac{\partial f}{\partial y}$ if $f(x, y) = 2x + 3y$.

1. Treat $y$ as the variable here and $x$ as the constant.
    
2. $\frac{\partial f}{\partial y} = 0 + 3 = 3$.
    

## Gradient Descent

The intuition behind partial derivatives is to think about how a single variable in a multidimensional function affects the output of that function. $\frac{\partial f}{\partial x}$ asks, “if I only change $x$ and keep all other variables constant, how does that change in $x$ affect the output of my function $f$?”.

What if I could find the partial derivative of my machine learning model’s cost with respect to a single variable? Then I could tweak that variable accordingly to minimize the cost as much as possible.

Partial derivatives allow us to find how any variable affects the cost of a model and tweak it accordingly to make the cost smaller or larger at our will.

If $\frac{\partial f}{\partial x}$ is positive, like say $\frac{\partial f}{\partial x} = 2$, then it translates to, “if $x$ increases by some small value, then the function $f$ increases by that small value times $2$.”

If $\frac{\partial f}{\partial x}$ is negative, like say $\frac{\partial f}{\partial x} = -2$, then it translates to, “if $x$ increases by some small value, then the function $f$ _decreases_ by that small value times $2$.”

Let’s say the cost function of the model has some variable/parameter called $w$. If $\frac{\partial C}{\partial w}$ is positive, that means if $w$ increases, then the cost $C$ also increases. So let’s do something smart — let’s decrease the value of $w$. If $w$ decreases, then so will $C$.

This is the heart of machine learning — **gradient descent**. Let’s say that our cost function $C$ has $1000$ variables, named $w_1, w_2$, etc., making it a whopping $1000$-dimensional function. We notate $C$ as $C(w_1, w_2, \dots, w_n)$

The gradient of $C$ is denoted as $\nabla C$, which is just the collection of all the partial derivatives of $C$ with respect to each one of its $1000$ variables:

$$\nabla C = \begin{bmatrix} \frac{\partial C}{\partial w_1} & \frac{\partial C}{\partial w_2} & \dots & \frac{\partial C}{\partial w_{1000}} \end{bmatrix}$$

It’s just a vector. The partial derivative of cost with respect to its first variable, $\frac{\partial C}{\partial w_1}$ becomes the first entry, and then so on until $\frac{\partial C}{\partial w_{1000}}$.

The gradient gives us mastery over the once beastly cost function — we now know how tweaking each variable changes the cost function. You now have a thousand dials to tweak at your will, allowing you to omnisciently change the cost.

If a machine learning model has $\nabla C$, it knows exactly how each dial changes the cost and how much to turn each of them.

For example, if $\frac{\partial C}{\partial w_1} = 1$ and $\frac{\partial C}{\partial w_2} = 9$, then we can see that $\frac{\partial C}{\partial w_2}$ has a bigger effect on the cost function. You increase the variable $w_2$ by $1$ unit, and the cost $C$ will increase by $9$!

Thus the knob $\frac{\partial C}{\partial w_2}$ gives us the biggest bang for our buck in terms of changing the cost.

## Chain rule with Partial Derivatives

Chain rule with partial derivatives builds on the normal chain rule idea.

Let’s say we have a function $v = 3x + 4y$, $x = 3a^2$, and $y = 4b^2$. How can I get $\frac{\partial v}{\partial a}$ or $\frac{\partial v}{\partial b}$ if I’m dealing with composed functions nested within each other?

We can try substituting in $x$ in terms of $a$ and $y$ in terms of $b$ to directly calculate $\frac{\partial v}{\partial a}$ and $\frac{\partial v}{\partial b}$, but what if $v$ was more complicated, like $3x^5 + 4y^2$?

Then substituting in $x = 3a^2$ and $y = 4b^2$ into $v$, we would end up with $v = 9a^{10} + 64b^4$, which is a lot more messier than working with each equation separately.

The chain rule simplifies calculations with complex algebraic expressions by tackling them piecemeal.

The function $v$ is made up of the variables $x$ and $y$, and $x$ is made up of $a$, and $y$ is made up of $b$. This tree is the single most helpful diagram to draw out before computing any partial derivatives.

If we want to find $\frac{\partial v}{\partial a}$, we need to travel from $v$ to $x$, giving us $\frac{\partial v}{\partial x}$, and then from $x$ to $a$, giving me $\frac{\partial x}{\partial a}$. We then multiply them together to create the chain rule:

$$\frac{\partial v}{\partial a} = \frac{\partial v}{\partial x} \frac{\partial x}{\partial a}$$

# The Perceptron Model

A neural network is roughly modeled after a human neuron. A neuron takes in an input, does something, and returns an output.

Neurons connect to other neurons, which in turn feed input to even more neurons.

So following that biological intuition, we represent networks as a collection of a bunch of **nodes**.

- Each node has a numeric value.
    
- We connect nodes to other nodes using **weights**, which work as multipliers to values.

![alt text](./Attachments/image.png)

In this first layer, we have two nodes. We observe three things:

- The first node’s value $= 3$ and the second node’s value $= 2$.
    
- The first node has a weight $= 4$ connecting it to the node in the second layer.
    
- The second node has a weight $= 8$ connecting it to the node in the second layer.
    

For the node in the 2nd layer, how did we know that the value was $28$?

To get the value of a node that is being connected to from nodes in the previous layer, we basically sum up the node value times the connecting weight, for all nodes connecting to that node.

1. First node has value $3$, with weight $4$. Multiply the node and weight value together, and the product is $12$.
    
2. Second node has value $2$, with weight $8$. Multiply the node and weight value together, and the product is $16$.
    
3. Add these two products together, and you get $12 + 16 = 28$.
    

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
    

A bias is important because if each of our weights were $0$, then the resulting neuron values for the second layer would always be $0$. The $0$ would propagate throughout each layer, until the entire network just computes $0$.

A bias avoids that by adding a value at the end of each neuron calculation, unaffected by multiplication with $0$.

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

So our neural network will compute a cost function $C$ that includes all those weights and biases, and it can learn how to update those weights and biases accordingly to minimize the cost through the gradient $\nabla C$.

# Neural Network Notation

## Layers of a Network

Think of the standard ./Attachments/image of a brain: you think of a neurons connecting to other neurons for miles and miles, not a giant wall of neurons linked side by side.

Neural network layers are based on the same premise. We have three types of layers:

- **Input layer:** This is the first layer in a neural network, but it’s also not really a layer. We think of the input layer as the raw _input_ to the model, not actually part of the neural network itself.
    
- **Hidden layers:** All layers in between the input layer and output layer are called _hidden layers_. As the name implies, we don’t have any intuitive way to describe what they do behind the scenes. We can only interpret what the input layer means — raw input — and what the output layer means —the network’s output. The hidden layers? They’re just pure computation.
    
- **Output layer:** The last layer is the output layer, which should output the prediction of the network.

![meow](./Attachments/Notes-2026-12-22-13.png)

We can architect a network to solve any problem possible. For example, what if we want to predict if a person is at risk for cardiovascular disease solely based off their weight and height? Here are the numbers:

- **Input layer:** We take in two inputs — a person’s weight and height — so our input layer will have _two_ nodes.
    
- **Hidden layer:** As many nodes and layers as we want. Sky’s the limit.
    
- **Output layer:** There are only two possibilities — the person is at risk for cardiovascular disease or not at risk — which means we can encode that with a single probability output. $0$ for not at risk, and $1$ for at risk. The output layer will then have one node, since we only have to output one number.
    

When working with layers, it’s essential to number each layer and know how many nodes each layer has.

We count layers starting at the first hidden layer, excluding the input layer (it’s raw input so it doesn’t count).

> However, we will also count the input layer as the 0th layer sometimes, since it makes the math and notation easier. Just understand the convention is to always label the first hidden layer as the 1st layer of the network.

Let's take the following example:

![alt text](./Attachments/image-2.png)

In the above network, we have two hidden layers and one output layer, so we have **3** layers total.

We represent the total amount of layers in the network using the variable $L$, and here $L = 3$.

For counting nodes, we represent the number of nodes in each layer with $n^{[l]}$, where $l$ is the layer number. For this, you can optionally include the input layer, which we would represent with $0$.

Let’s write out all the layer size notations for $n^{[l]}$ for all layer numbers:

$$n^{[0]} = 2, \quad n^{[1]} = 3, \quad n^{[2]} = 3, \quad n^{[3]} = 1$$

## Weights

We want to find some elegant way to represent the set of weights that connect the current layer (layer $1$) to the previous layer (layer $0$), but how can we do that? Is there a pattern?

Let’s walk through our thinking:

- Each node in the 0th layer connects to every node in the 1st layer.
    
- There are three nodes in the 1st layer, so each node in the 0th layer has $3$ connections.
    
- There are $2$ nodes in the 0th layer, so we have $3 \times 2 = 6$ connections, meaning there are $6$ weights total.
    

We found out how many weights there are in between the 0th and 1st layers, but we can expand that for any layer.

> For any layer $l$, there will always be $n^{[l]} \times n^{[l-1]}$ weights connecting layer $l-1$ to $l$.

Here $l = 1$, so $n^{[l]} = 3$ (number of nodes in layer $1$), and $n^{[l-1]} = 2$ (number of nodes in layer $0$). We get $3 \times 2 = 6$ weights, just like before.

![alt text](./Attachments/image-4.png)

Here is our goal:

1. **Represent each layer of the network as a matrix** (reshaped from a vector).
    
2. **Represent each set of weights in between two layers as a matrix.**
    

We can:

1. Gather the weights from 1st neuron and place them in a vector: $[5, 6, 7]$
    
2. Gather the weights from 2nd neuron and place them in a vector: $[8, 9, 10]$
    
3. Notice how we can represent the nodes in 0th layer as a $2 \times 1$ matrix ($2$ rows, $1$ column), which is pretty much the same thing as a vector.
    
4. Notice how we can represent the nodes in 1st layer as a $3 \times 1$ matrix ($3$ rows, $1$ column), which is pretty much the same thing as a vector.
    

Let’s introduce new terminology:

- **Row vector:** A vector with $n$ elements reshaped to be a matrix with a single row, having dimensions $1 \times n$.
    
- **Column vector:** A vector with $n$ elements reshaped to be a matrix with a single column, having dimensions $n \times 1$.
    

By reshaping any layer of nodes to be row vectors and column vectors (which are $2$-dimensional matrices) instead of just leaving them as $1\text{D}$ vectors, the math works out in our favor.

After all, why deal with 16 different vectors when you can deal with 2 matrices instead?

So we want to create a matrix multiplication equation that multiplies a $2 \times 1$ matrix by the matrix of weights and then results in a $3 \times 1$ matrix.

Let’s try it out:

$$\begin{bmatrix} 2 \\ 3 \end{bmatrix} \begin{bmatrix} 5 & 6 & 7 \\ 8 & 9 & 10 \end{bmatrix} = \begin{bmatrix} ? \\ ? \\ ? \end{bmatrix}$$

Our dimensions are wrong! We can’t multiply a $2 \times 1$ matrix by a $2 \times 3$ matrix since the middle dimensions don’t match up.

Let’s try again via the transposing the column vector to be a row vector instead.

$$\begin{bmatrix} 2 & 3 \end{bmatrix} \begin{bmatrix} 5 & 6 & 7 \\ 8 & 9 & 10 \end{bmatrix} = \begin{bmatrix} 2 \cdot 5 + 3 \cdot 8 \\ 2 \cdot 6 + 3 \cdot 9 \\ 2 \cdot 7 + 3 \cdot 10 \end{bmatrix}$$

Ok, so this works. Notice how we got the exact same answers when we did the dot product manually, but now we have a concise representation of all the node values in the 1st layer.

Although this is a perfectly fine solution (and a lot better than the dot products), we will take it one step further to make building neural networks even easier.

**Let’s transpose the weights matrix and make it the first matrix in the matrix multiplication**.

Remember that if you have two matrices $M_1$ and $M_2$ and then you multiply them together, then the law of transposition states the following: $(M_1 M_2)^T = M_2^T M_1^T$.

$$\begin{bmatrix} 5 & 8 \\ 6 & 9 \\ 7 & 10 \end{bmatrix} \begin{bmatrix} 2 \\ 3 \end{bmatrix} = \begin{bmatrix} 2 \cdot 5 + 3 \cdot 8 \\ 2 \cdot 6 + 3 \cdot 9 \\ 2 \cdot 7 + 3 \cdot 10 \end{bmatrix}$$

Now that we represented our weight matrix as a $3 \times 2$ matrix, we can extrapolate that process for any layer.

- The 0th layer has $2$ nodes, and since the 1st layer has $3$ nodes, each node in the 0th layer has $3$ weight connections.
    
- We treat the set of weight connections belong to a node in the 0th layer as a vector of size $3$, since there are $3$ connections.
    
- There are two nodes in the 0th layer, so we have $2$ sets of weights.
    
- To form the weight matrix, we stack the vectors side by side vertically, so each vector is its own column. This gives us a $3 \times 2$ matrix.
    

Now we can describe the dimensions of the weight matrix for any layer $l$ connecting the previous layer $l-1$.

> $W^{[l]}$ has dimensions $n^{[l]} \times n^{[l-1]}$ if $n^{[l]}$ is the number of nodes in layer $l$ and $n^{[l-1]}$ is the number of numbers in the previous layer $l-1$.

Using the formula, we can find the dimensions of all the wirghts in the network:

![[Notes-2026-12-22-23.png]]

- $W^{[1]}$: $3 \times 2$ matrix, derived from dimensions $n^{[1]} \times n^{[0]}$
    
- $W^{[2]}$: $3 \times 3$ matrix, derived from dimensions $n^{[2]} \times n^{[1]}$
    
- $W^{[3]}$: $1 \times 3$ matrix, derived from dimensions $n^{[3]} \times n^{[2]}$
    

## Biases

Biases are even simpler than weights. Since each neuron in a layer — except for the input layer — will have a bias, the matrix of biases for a layer will just be the exact same size as a layer itself.

The nodes in the input layer will not have any biases, but every node in the 1st layer will have biases. There are three nodes in the 1st layer, so there are three biases.

Just like how we represented the 1st layer as a $3 \times 1$ matrix, the biases in the first layer will also be a $3 \times 1$ matrix.

In general, we follow this rule to find the dimensions of the biases in a layer:

> For any layer $l$, the bias column vector matrix $b^{[l]}$ has dimensions $n^{[l]} \times 1$.

We now have all the building blocks we need to understand how neural networks compute an output in the feed-forward process:

# Feed Forward

Feed forward is the idea of calculating all node values for each layer, continuing until you reach the final layer and calculate the final output.

Consider the final output to just be the calculate values of the nodes in the last layer: the output layer.

However, to calculate the output layer, we need to calculate all the previous hidden layers. In a nutshell, that is feed forward.

There’s almost nothing new here — we just have to generalize the process.

## The Feed Forward Process

Let’s go back to our example, but now to generalize feed forward we need to describe this mathematical process using our neural network notation:

![alt text](./Attachments/image-5.png)

For now, let’s represent the column vector matrix of nodes in a layer as $z^{[l]}$ for some layer $l$.

Let’s write out what we know:

- $z^{[0]}$: the $2 \times 1$ matrix of elements $\begin{bmatrix} 3 \\ 2 \end{bmatrix}$, representing the 0th layer.
    
- $z^{[1]}$: the $2 \times 1$ matrix representing the 1st layer.
    
- $W^{[1]}$: the $2 \times 2$ matrix representing the weights connecting the 1st layer and 0th layer.
    
- $b^{[1]}$: the $2 \times 1$ matrix of elements $\begin{bmatrix} 1 \\ 4 \end{bmatrix}$, representing the biases for the 1st layer.
    

Now we’ll use notation to describe the calculations instead of numbers:

We matrix-multiply the weights $W^{[1]}$ by the nodes in the input layer, $z^{[0]}$.

For each node in the 1st layer, add their respective biases. This is the same as just overall adding the column vector $b^{[1]}$.

![alt text](./Attachments/image-6.png)

Just so we can double check our math, here are the calculations:

$$\begin{bmatrix} 4 & 8 \\ 1 & 10 \end{bmatrix} \begin{bmatrix} 3 \\ 2 \end{bmatrix} + \begin{bmatrix} 1 \\ 4 \end{bmatrix} = \begin{bmatrix} 29 \\ 27 \end{bmatrix}$$

We arrive at the same answer, so we know our formula is correct. Let’s put in words:

> To get the values for the nodes in the next layer, we need to matrix multiply the weight matrix by the node values from the previous layer, and then add the bias values to the result.

## Activation Functions

Once we get a value for the neuron with the weight matrix multiplication and bias addition, we need to squish that value down into something our networks can deal with.

An activation function does this modification. There are two important attributes an activation function must have:

1. Must be nonlinear, as in it CANNOT be in the form $g(z) = mz + b$.
    
2. Must compress the input to a predetermined range, like $0$ to $1$.
    

Why?

> Unimportant but nice intuition: Well, if the activation function were nonlinear, the best thing our neural network could do is simple linear regression. Essentially, it would just be a giant, sophisticated line of best fit predictor. We need nonlinearity to model complex functions.

The activation function we will be using is the sigmoid function, which looks like so:

![alt text](./Attachments/image19.png)

We will use this equation because it most closely models how a real neuron works: they are either on or off, but also have a small transition window that’s kind of a half-on half-off thing.

> A note for the future: the convention is to notate the activation function as $g(z)$.

The sigmoid function ranges between $0$ and $1$. As you go to the right, the sigmoid function output flatlines at $1$, and as you go to the left, the sigmoid function output flatlines at $0$.

Now that we know what an activation function is, we can go back to our network from before:

![alt text](./Attachments/image-7.png)

The $z^{[1]}$ calculation is just an intermediary step, where the first node in layer $1$ has value $27$, and the second node in layer $1$ has value $29$.

Now we pass those $z$ values into our sigmoid activation function $g(z) = \frac{1}{1 + e^{-z}}$ to get back the actual values for nodes in a layer, which we’ll denote as $a^{[l]}$.

When we pass in $27$ into $g(z)$, we get $g(27) = 0.99$. For $29$ into $g(z)$, we get $g(29) = 0.99$.

![alt text](./Attachments/image-8.png)

Now we can actually represent the 1st layer as it truly is: $a^{[1]} = [0.99, 0.99]$.

Essentially, we’re following these steps:

1. Calculate $z^{[l]}$, which we can consider as our unprocessed output.
    
2. Calculate $a^{[l]}$, which we can consider as plugging in $z^{[l]}$ into our choice of activation function (sigmoid) to get the final processed output $a^{[l]}$, which represents the final values of nodes in a layer $l$.
    

Let’s put these calculations into a formula:

![alt text](./Attachments/image-9.png)

So the feed forward process has these steps:

1. Matrix multiply the weight matrix by the activations of the previous layer, and then add the bias matrix of the current layer. This gives you the pre-activated node values for a layer $l$, $z^{[l]}$.
    
2. Pass in the pre-activated layer $z^{[l]}$ into sigmoid activation function $g(z)$ to get $a^{[l]}$. This represents the final values of nodes in a layer.
    

Before we completely generalize for any layer $l$, we have to talk about inputs and outputs.

## Inputs and Outputs

Going back to the tenets of machine learning, we need data for a machine to learn — lots of it.

Returning to the cardiovascular disease example, we fed our network two inputs — their height and weight. What if we have $10{,}000$ rows in a database, each representing a person’s height and weight? We’d have a $10{,}000 \times 2$ matrix of input data. We would call each person a training sample, and since we have records of $10{,}000$ people, we have $10{,}000$ training samples.

We notate the matrix of input data as $X$.

We also have a database of $10{,}000$ rows, corresponding to the same people, each with a number that’s either $0$ or $1$.

$0$ if they are not at risk for cardiovascular disease, and $1$ if they are. This is what we want for our output data.

We notate the matrix of output data as $Y$. Since the output data was a $1$-dimensional vector, it’s better to make it a column vector matrix since that makes the math easier.

Let’s pick one person to be our only training sample — Hamza, who weights 65 kgs and is 175 cm tall.

We represent Hamza in the training sample as $X^{[i]}$ for the $i\text{th}$ training sample, which we will represent as $X^{[i]} = [65, 175]$

![alt text](./Attachments/image-10.png)

Let’s do the calculations for layer $1$ and make sure our dimensions match:

- $a^{[0]}$ is our input layer with dimensions $2 \times 1$ since the input layer has $2$ nodes.
    
- $a^{[1]}$ is the 1st layer activations with dimensions $3 \times 1$ since layer $1$ has $3$ nodes.
    
- $W^{[1]}$ is our weight matrix layer with dimensions $n^{[1]} \times n^{[0]} = 3 \times 2$.
    
- $b^{[1]}$ is the bias matrix for layer $1$ with dimensions $3 \times 1$ since the first layer has $3$ nodes.
    

Here are the equations:

$$z^{[1]} = W^{[1]} a^{[0]} + b^{[1]}$$
$$a^{[1]} = g(z^{[1]})$$

The great thing about the way we set up our notation is that we don’t actually have to check our math. As long as the matrix dimensions are correct and multiply correctly, we can be 99% sure our math is doing it’s thing.

Let’s walk through the dimensions:

![alt text](./Attachments/image-11.png)

For any layer $l$, the following is the feed forward process for a neural network:

$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$$
$$a^{[l]} = g(z^{[l]})$$

Once you get to the last layer $L = 3$, you’ll get the final output of the network: $a^{[L]}$.

## The Output

Note that all nodes in the network will have a value between $0$ and $1$ because of the sigmoid activation function, which allows us to model probability.

In machine learning, we notate the output of a machine learning model in a special way: $\hat{y}$.

$\hat{y}$ represents the prediction of the network, and we compare $\hat{y}$ to $y$ (the true values we’re the testing the model on) to create an error metric for the model that measures how poorly the network predicts the stuff we want.

Let’s go back to Hamza: what if the network predicts that Hamza, the training sample $[65, 175]$ has a $0.72$ probability of being at risk at cardiovascular disease, but it turns out Hamza’s true diagnosis is that he’s not at risk for cardiovascular disease.

So when we compare our predicted value $\hat{y} = 0.72$ (72% probability of being at risk for cardiovascular disease) to $y = 0$ (no risk of cardiovascular disease), then the cost for our model is $(\text{predicted} - \text{expected})$, which equals $0.72$.

This simplistic cost model has the highest possible cost being $1$ (completely wrong) and the lowest possible cost as $0$ (completely right).

Getting a cost of $0$ means that our predicted value $\hat{y}$ should be exactly equal to $y$, which means the cost $\hat{y} - y = 0$, which is what we want.

Before we write the code for the feed forward process, let’s talk it through:

1. Randomly initialize the weights and biases for the network.
    
2. Do the feed forward process for each training sample.
    
3. Get the $\hat{y}$ at the end of the feed forward process for each training sample.
    
4. Come up with a cost metric for the network across all training samples.
    

The final step is to vectorize the entire process across all training examples.

# Vectorization

Cost calculations are only easy if we can vectorize across all training samples first.

Let’s revisit the $10{,}000$ records of height and weight data. The matrix of training input data we called $X$ had dimensions $10{,}000 \times 2$.

Vectorizing our training data means that instead of looping and doing the feed forward process for all training samples, we do the feed forward on all the training data at once.

To make the future math easier, we transpose $X$ into a $2 \times 10{,}000$ matrix, or more commonly referred to as $n \times m$, where $n$ is the number of features and $m$ is the number of training samples.

What do we mean by features? We can think of it as the number of variables we feed into the network.

- Our network takes in the height and weight of person to predict whether or not they are at risk of cardiovascular disease.
    
- Height and weight are the two variables we use an input for the network, so we call them our two features.
    

Features, input layer, $X$ — all interchangeable. So it’s a bit confusing to say $X$ is an $n \times m$ matrix, when $n^{[0]} \times m$ is much easier to understand.

So the input to our network is no longer a column vector with dimensions $n^{[0]} \times 1$. Rather, we’ll represent it as many input layers at once using the input matrix $X$ with dimensions $n^{[0]} \times m$.

We’ll modify the notation as follows:

- $X$: the $n^{[0]} \times m$ matrix of training data. The same thing as the input layer.
    
- $A^{[0]}$: the same thing as $X$, just notated differently to be compatible with the 0th layer alternate definition for the input layer.
    

In general, we will represent the vectorized layer of activations across all training samples for a layer $l$ as $A^{[l]}$. These vectorized activation layers will always have $m$ (number of training samples) columns, and their number of rows is equal to the number of nodes in that layer, $n^{[l]}$.

> Sidenote: Although we’re always technically dealing with matrices, we only notate a matrix with a capital letter if it has more than one column, as in it can’t be shaped into a vector. So now our activations

We don’t vectorize the weights and biases of our network because we only want one copy of the weights and biases to generalize for all training samples.

Let’s revisit the math, keeping in mind the following:

- $n^{[0]}: 2$
    
- $n^{[1]}: 3$

![alt text](./Attachments/image-12.png)

1. We multiply the weights matrix of dimensions $3 \times 2$ by the vectorized input layer of dimensions $2 \times m$ to get a $3 \times m$ matrix as a result.
    
2. It’s impossible to add a $3 \times 1$ matrix and a $3 \times m$ matrix together. The bias matrix is $3 \times 1$, but we need to stretch it to have dimensions $3 \times m$ by copying it over and over $m$ times. This process is called broadcasting. Then we can just add two $3 \times m$ matrices together to get $Z^{[1]}$ as a $3 \times m$ matrix.
    

For the final activation output:

$$A^{[1]} = g(Z^{[1]})$$

We know that both $Z^{[1]}$ and $A^{[1]}$ have the same dimensions, so this is fairly easy.

Let’s expand this for any layer $l$:

$$Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$$
$$A^{[l]} = g(Z^{[l]})$$

- $Z^{[l]}$: pre-activation values for layer $l$, vectorized across all training samples. Has dimensions $n^{[l]} \times m$.
    
- $A^{[l]}$: post-activation node values for layer $l$, vectorized across all training samples. Has dimensions $n^{[l]} \times m$.
    
- $A^{[l-1]}$: node values for layer $l-1$, vectorized across all training samples. Has dimensions $n^{[l-1]} \times m$.
    
- $W^{[l]}$: matrix of weights between layer $l-1$ to $l$, with dimensions $n^{[l]} \times n^{[l-1]}$.
    

**Small standardization and math catches from the original text** (kept original wording/values in the body above except for superscript standardization):

- **Superscript standardization:** Mixed forms (`n^{(1)}`, `n^[l]`, `n⁽ˡ⁾`, `W⁽¹⁾`, `l1`) were unified to bracket superscripts (`$n^{[l]}$`, `$W^{[1]}$`, `$l-1$`) to match your display equations.
    
- **Chain rule example:** Substituting $x = 3a^2$ and $y = 4b^2$ into $v = 3x^5 + 4y^2$ gives $v = 3(243a^{10}) + 64b^4 = 729a^{10} + 64b^4$, not $9a^{10} + 64b^4$.
    
- **Matrix shape under Weights:** $\begin{bmatrix} 2 & 3 \end{bmatrix}\begin{bmatrix} 5 & 6 & 7 \\ 8 & 9 & 10 \end{bmatrix}$ is $(1 \times 2)(2 \times 3)$, which produces a $1 \times 3$ **row** vector, not a $3 \times 1$ column vector (the transposed form right after it gives the $3 \times 1$ column vector).
    
- **Activation Functions wording & order:** The quote says "if the activation function were **nonlinear**" where it means **linear**, and the paragraph below the feed-forward matrix flips the entries ($27$ and $29$ vs. $\begin{bmatrix} 29 \\ 27 \end{bmatrix}$).
    
- **Matrix notation sidenote:** The sidenote under Vectorization cuts off at `So now our activations`, and the Weights quote says `number of numbers` instead of `number of nodes`.


