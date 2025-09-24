import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec

class NeuralNetwork:
    def __init__(self, input_nodes, hidden_nodes, output_nodes, learning_rate, activation_func='sigmoid'):
        self.input_nodes = input_nodes
        self.hidden_nodes = hidden_nodes
        self.output_nodes = output_nodes
        self.learning_rate = learning_rate
        self.activation_func_name = activation_func

        # Initialize weights with random values
        self.weights_ih = np.random.uniform(-1, 1, (self.hidden_nodes, self.input_nodes))
        self.weights_ho = np.random.uniform(-1, 1, (self.output_nodes, self.hidden_nodes))

        # Initialize biases with random values
        self.bias_h = np.random.uniform(-1, 1, (self.hidden_nodes, 1))
        self.bias_o = np.random.uniform(-1, 1, (self.output_nodes, 1))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def dsigmoid(self, y):
        return y * (1 - y)

    def relu(self, x):
        return np.maximum(0, x)

    def drelu(self, y):
        return (y > 0).astype(float)

    def get_activation_func(self):
        if self.activation_func_name == 'sigmoid':
            return self.sigmoid
        elif self.activation_func_name == 'relu':
            return self.relu
        else:
            raise ValueError("Unsupported activation function")

    def get_dactivation_func(self):
        if self.activation_func_name == 'sigmoid':
            return self.dsigmoid
        elif self.activation_func_name == 'relu':
            return self.drelu
        else:
            raise ValueError("Unsupported activation function derivative")

    def feedforward(self, input_array):
        inputs = np.array(input_array).reshape(self.input_nodes, 1)
        activation_func = self.get_activation_func()

        # Generate hidden outputs
        hidden = np.dot(self.weights_ih, inputs)
        hidden = hidden + self.bias_h
        hidden = activation_func(hidden)

        # Generate output outputs
        outputs = np.dot(self.weights_ho, hidden)
        outputs = outputs + self.bias_o
        outputs = activation_func(outputs) # Using same activation for output for simplicity

        return inputs, hidden, outputs

    def train(self, input_array, target_array):
        inputs = np.array(input_array).reshape(self.input_nodes, 1)
        targets = np.array(target_array).reshape(self.output_nodes, 1)
        activation_func = self.get_activation_func()
        dactivation_func = self.get_dactivation_func()

        # Feedforward
        inputs, hidden, outputs = self.feedforward(input_array)

        # Calculate output errors
        output_errors = targets - outputs

        # Calculate output gradients
        gradients = dactivation_func(outputs)
        gradients = gradients * output_errors
        gradients = gradients * self.learning_rate

        # Calculate hidden to output deltas
        hidden_T = hidden.T
        weights_ho_deltas = np.dot(gradients, hidden_T)

        # Adjust hidden to output weights and biases
        self.weights_ho += weights_ho_deltas
        self.bias_o += gradients

        # Calculate hidden errors
        weights_ho_T = self.weights_ho.T
        hidden_errors = np.dot(weights_ho_T, output_errors)

        # Calculate hidden gradients
        hidden_gradients = dactivation_func(hidden)
        hidden_gradients = hidden_gradients * hidden_errors
        hidden_gradients = hidden_gradients * self.learning_rate

        # Calculate input to hidden deltas
        inputs_T = inputs.T
        weights_ih_deltas = np.dot(hidden_gradients, inputs_T)

        # Adjust input to hidden weights and biases
        self.weights_ih += weights_ih_deltas
        self.bias_h += hidden_gradients

        return outputs, output_errors, hidden_errors

def generate_training_data(num_points=100, canvas_size=400):
    training_data = []
    cluster1_center = np.array([100, 100])
    cluster2_center = np.array([300, 300])
    cluster_spread = 50

    for _ in range(num_points):
        if np.random.rand() < 0.5: # Cluster 1 (Class 0)
            x = cluster1_center[0] + np.random.uniform(-1, 1) * cluster_spread
            y = cluster1_center[1] + np.random.uniform(-1, 1) * cluster_spread
            output = 0
        else: # Cluster 2 (Class 1)
            x = cluster2_center[0] + np.random.uniform(-1, 1) * cluster_spread
            y = cluster2_center[1] + np.random.uniform(-1, 1) * cluster_spread
            output = 1

        x = max(0, min(canvas_size, x))
        y = max(0, min(canvas_size, y))

        training_data.append({
            'inputs': [x / canvas_size, y / canvas_size], # Normalize inputs
            'targets': [output]
        })
    return training_data

def calculate_loss(predictions, targets):
    return np.mean((targets - predictions)**2)

def calculate_accuracy(predictions, targets):
    predicted_classes = (predictions > 0.5).astype(int)
    target_classes = targets.astype(int)
    return np.mean(predicted_classes == target_classes)

# --- Global Variables for GUI ---
nn = None
training_data = []
loss_history = []
accuracy_history = []
animation = None
current_epoch_frame = 0

# --- Configuration ---
INPUT_NODES = 2
OUTPUT_NODES = 1
NUM_DATA_POINTS = 100
CANVAS_SIZE = 400
MAX_EPOCHS_DISPLAY = 500 # Max frames for animation, each frame trains 10 times

# Define different network configurations
NETWORK_CONFIGS = {
    "Simple Sigmoid (2-4-1)": {
        "hidden_nodes": 4,
        "activation": "sigmoid"
    },
    "Simple ReLU (2-4-1)": {
        "hidden_nodes": 4,
        "activation": "relu"
    },
    "Deeper Sigmoid (2-8-4-1)": { # Example of a more complex network (not fully implemented in NN class yet)
        "hidden_nodes": 8, # This would need a more flexible NN class
        "activation": "sigmoid"
    }
}


def setup_network():
    global nn, training_data, loss_history, accuracy_history, current_epoch_frame
    
    selected_config_name = network_type_var.get()
    config = NETWORK_CONFIGS[selected_config_name]

    learning_rate = float(learning_rate_var.get())
    
    # For now, only hidden_nodes and activation are configurable via NETWORK_CONFIGS
    # A more advanced NN class would handle multiple hidden layers
    nn = NeuralNetwork(INPUT_NODES, config["hidden_nodes"], OUTPUT_NODES, learning_rate, config["activation"])
    
    training_data = generate_training_data(NUM_DATA_POINTS, CANVAS_SIZE)
    loss_history = []
    accuracy_history = []
    current_epoch_frame = 0
    
    draw_all_plots() # Call a unified drawing function
    update_manual_prediction_point()

def draw_all_plots():
    # Draw ax1 (Training Data & Decision Boundary)
    ax1.clear()
    ax1.set_title('Training Data & Decision Boundary')
    ax1.set_xlim(0, CANVAS_SIZE)
    ax1.set_ylim(0, CANVAS_SIZE)
    ax1.set_aspect('equal', adjustable='box')

    # Plot initial training data
    for data in training_data:
        x, y = data['inputs'][0] * CANVAS_SIZE, data['inputs'][1] * CANVAS_SIZE
        color = 'blue' if data['targets'][0] == 1 else 'red'
        ax1.plot(x, y, 'o', color=color, markersize=5)

    # Draw ax2 (Training Metrics)
    ax2.clear()
    ax2.set_title('Training Metrics (Loss & Accuracy)')
    ax2.set_xlim(0, MAX_EPOCHS_DISPLAY)
    ax2.set_ylim(0, 1)
    ax2.legend() # To show empty legend initially
    if loss_history:
        ax2.plot(loss_history, color='red', label='Loss')
        ax2.plot(accuracy_history, color='blue', label='Accuracy')
        ax2.text(0.95, 0.95, f'Loss: {loss_history[-1]:.4f}', transform=ax2.transAxes, ha='right', va='top', color='red')
        ax2.text(0.95, 0.90, f'Acc: {accuracy_history[-1]*100:.2f}%', transform=ax2.transAxes, ha='right', va='top', color='blue')


    # Draw ax3 (Neural Network Structure)
    ax3.clear()
    ax3.set_title('Neural Network Structure')
    ax3.set_xlim(-0.5, 2.5) # 0: input, 1: hidden, 2: output
    ax3.set_ylim(-0.5, max(INPUT_NODES, nn.hidden_nodes, OUTPUT_NODES) - 0.5) # Use nn.hidden_nodes
    ax3.axis('off') # Hide axes for a cleaner look
    draw_network_structure(ax3, nn, [0,0]) # Draw initial network structure with dummy input
    
    fig.canvas.draw_idle()

def draw_network_structure(ax, nn_instance, current_input_array):
    ax.clear()
    ax.set_title(f'Network ({nn_instance.activation_func_name.capitalize()})')
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, max(nn_instance.input_nodes, nn_instance.hidden_nodes, nn_instance.output_nodes) - 0.5)
    ax.axis('off')

    # Node positions (x-coordinates for layers, y-coordinates for nodes within layer)
    input_pos = [(0, i) for i in range(nn_instance.input_nodes)]
    hidden_pos = [(1, i) for i in range(nn_instance.hidden_nodes)]
    output_pos = [(2, i) for i in range(nn_instance.output_nodes)]

    # Feedforward to get current activations
    inputs_val, hidden_val, outputs_val = nn_instance.feedforward(current_input_array)

    # Draw Input Layer
    for i, (x, y) in enumerate(input_pos):
        ax.add_patch(plt.Circle((x, y), 0.4, color='lightgray', ec='black', zorder=4))
        ax.text(x, y, f'I{i+1}\n{inputs_val[i][0]:.2f}', ha='center', va='center', fontsize=8, zorder=5)

    # Draw Hidden Layer
    for i, (x, y) in enumerate(hidden_pos):
        color = 'lightgreen' if hidden_val[i][0] > 0.5 else 'lightgray'
        ax.add_patch(plt.Circle((x, y), 0.4, color=color, ec='black', zorder=4))
        ax.text(x, y, f'H{i+1}\n{hidden_val[i][0]:.2f}', ha='center', va='center', fontsize=8, zorder=5)

    # Draw Output Layer
    for i, (x, y) in enumerate(output_pos):
        color = 'lightgreen' if outputs_val[i][0] > 0.5 else 'lightgray'
        ax.add_patch(plt.Circle((x, y), 0.4, color=color, ec='black', zorder=4))
        ax.text(x, y, f'O{i+1}\n{outputs_val[i][0]:.2f}', ha='center', va='center', fontsize=8, zorder=5)

    # Draw Weights (Input to Hidden)
    for i in range(nn_instance.input_nodes):
        for j in range(nn_instance.hidden_nodes):
            weight = nn_instance.weights_ih[j, i]
            color = 'green' if weight > 0 else 'red'
            alpha = min(1, abs(weight)) # Intensity based on weight magnitude
            ax.plot([input_pos[i][0] + 0.4, hidden_pos[j][0] - 0.4],
                    [input_pos[i][1], hidden_pos[j][1]],
                    color=color, alpha=alpha, linewidth=abs(weight)*2, zorder=1)

    # Draw Weights (Hidden to Output)
    for i in range(nn_instance.hidden_nodes):
        for j in range(nn_instance.output_nodes):
            weight = nn_instance.weights_ho[j, i]
            color = 'green' if weight > 0 else 'red'
            alpha = min(1, abs(weight))
            ax.plot([hidden_pos[i][0] + 0.4, output_pos[j][0] - 0.4],
                    [hidden_pos[i][1], output_pos[j][1]],
                    color=color, alpha=alpha, linewidth=abs(weight)*2, zorder=1)


def update_plots(frame):
    global nn, training_data, loss_history, accuracy_history, current_epoch_frame

    epochs_per_frame = 10
    total_epochs = int(epochs_var.get())

    if current_epoch_frame * epochs_per_frame >= total_epochs:
        if animation:
            animation.event_source.stop()
        train_button.config(state=tk.NORMAL)
        reset_button.config(state=tk.NORMAL)
        print("Training complete!")
        return fig,

    # Train for a few steps per frame
    for _ in range(epochs_per_frame):
        if current_epoch_frame * epochs_per_frame + _ >= total_epochs:
            break
        data = training_data[np.random.randint(len(training_data))]
        nn.train(data['inputs'], data['targets'])

    current_epoch_frame += 1

    # Clear previous plots
    ax1.clear()
    ax1.set_title('Training Data & Decision Boundary')
    ax1.set_xlim(0, CANVAS_SIZE)
    ax1.set_ylim(0, CANVAS_SIZE)
    ax1.set_aspect('equal', adjustable='box')

    # Create meshgrid for decision boundary
    xx, yy = np.meshgrid(np.linspace(0, CANVAS_SIZE, 50), np.linspace(0, CANVAS_SIZE, 50))
    grid_inputs = np.c_[xx.ravel() / CANVAS_SIZE, yy.ravel() / CANVAS_SIZE]
    predictions_boundary = np.array([nn.feedforward(inp)[2][0][0] for inp in grid_inputs])
    Z = predictions_boundary.reshape(xx.shape)
    ax1.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=['#ffcccc', '#ccffcc'], alpha=0.4)

    # Plot training data points with current predictions
    for data in training_data:
        x, y = data['inputs'][0] * CANVAS_SIZE, data['inputs'][1] * CANVAS_SIZE
        target_color = 'blue' if data['targets'][0] == 1 else 'red'
        
        _, _, output = nn.feedforward(data['inputs'])
        prediction_value = output[0][0]
        predicted_class = 1 if prediction_value > 0.5 else 0
        
        # Plot actual target color
        ax1.plot(x, y, 'o', color=target_color, markersize=5)
        
        # Add prediction text
        text_color = 'green' if predicted_class == data['targets'][0] else 'purple'
        ax1.text(x + 8, y + 3, f'{prediction_value:.2f}', color=text_color, fontsize=8)

    # Plot manual prediction point if valid
    manual_x = float(manual_x_var.get())
    manual_y = float(manual_y_var.get())
    if not np.isnan(manual_x) and not np.isnan(manual_y):
        ax1.plot(manual_x, manual_y, 'o', color='orange', markersize=10, markeredgecolor='black', markeredgewidth=2)

    # Calculate and store metrics
    all_predictions = np.array([nn.feedforward(data['inputs'])[2][0][0] for data in training_data])
    all_targets = np.array([data['targets'][0] for data in training_data])
    
    loss = calculate_loss(all_predictions, all_targets)
    accuracy = calculate_accuracy(all_predictions, all_targets)
    
    loss_history.append(loss)
    accuracy_history.append(accuracy)

    # Keep history length manageable
    if len(loss_history) > MAX_EPOCHS_DISPLAY:
        loss_history.pop(0)
        accuracy_history.pop(0)

    # Update metrics graph
    ax2.clear()
    ax2.set_title('Training Metrics (Loss & Accuracy)')
    ax2.set_xlim(0, MAX_EPOCHS_DISPLAY)
    ax2.set_ylim(0, 1)
    ax2.plot(loss_history, color='red', label='Loss')
    ax2.plot(accuracy_history, color='blue', label='Accuracy')
    ax2.legend()
    ax2.text(0.95, 0.95, f'Loss: {loss:.4f}', transform=ax2.transAxes, ha='right', va='top', color='red')
    ax2.text(0.95, 0.90, f'Acc: {accuracy*100:.2f}%', transform=ax2.transAxes, ha='right', va='top', color='blue')

    # Update network structure visualization
    # Use a random training data point for network visualization during training
    random_data_point = training_data[np.random.randint(len(training_data))]
    draw_network_structure(ax3, nn, random_data_point['inputs'])

    return fig,

def start_training():
    global animation
    if animation:
        animation.event_source.stop() # Stop any previous animation
    
    train_button.config(state=tk.DISABLED)
    reset_button.config(state=tk.DISABLED)
    setup_network() # Reset network and data
    
    animation = FuncAnimation(fig, update_plots, frames=range(MAX_EPOCHS_DISPLAY), blit=False, interval=50, repeat=False)
    canvas.draw_idle()

def reset_gui_and_network():
    global animation
    if animation:
        animation.event_source.stop()
        animation = None
    setup_network()
    train_button.config(state=tk.NORMAL)
    reset_button.config(state=tk.NORMAL)
    manual_prediction_var.set("--")

def make_manual_prediction():
    if nn is None:
        manual_prediction_var.set("Train first!")
        return

    try:
        x = float(manual_x_var.get())
        y = float(manual_y_var.get())
    except ValueError:
        manual_prediction_var.set("Invalid input")
        return

    if not (0 <= x <= CANVAS_SIZE and 0 <= y <= CANVAS_SIZE):
        manual_prediction_var.set("Out of bounds (0-400)")
        return

    normalized_inputs = [x / CANVAS_SIZE, y / CANVAS_SIZE]
    _, _, output = nn.feedforward(normalized_inputs)
    prediction_value = output[0][0]
    predicted_class = 1 if prediction_value > 0.5 else 0

    manual_prediction_var.set(f"{prediction_value:.4f} (Class: {predicted_class})")
    update_manual_prediction_point(normalized_inputs) # Pass manual input to update network structure

def update_manual_prediction_point(*args):
    # This function is called when manual X/Y inputs change or after a manual prediction
    if nn:
        # Redraw ax1 (data plot)
        ax1.clear()
        ax1.set_title('Training Data & Decision Boundary')
        ax1.set_xlim(0, CANVAS_SIZE)
        ax1.set_ylim(0, CANVAS_SIZE)
        ax1.set_aspect('equal', adjustable='box')

        # Create meshgrid for decision boundary
        xx, yy = np.meshgrid(np.linspace(0, CANVAS_SIZE, 50), np.linspace(0, CANVAS_SIZE, 50))
        grid_inputs = np.c_[xx.ravel() / CANVAS_SIZE, yy.ravel() / CANVAS_SIZE]
        predictions_boundary = np.array([nn.feedforward(inp)[2][0][0] for inp in grid_inputs])
        Z = predictions_boundary.reshape(xx.shape)
        ax1.contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=['#ffcccc', '#ccffcc'], alpha=0.4)

        # Plot training data points
        for data in training_data:
            x, y = data['inputs'][0] * CANVAS_SIZE, data['inputs'][1] * CANVAS_SIZE
            color = 'blue' if data['targets'][0] == 1 else 'red'
            ax1.plot(x, y, 'o', color=color, markersize=5)
        
        manual_x = float(manual_x_var.get())
        manual_y = float(manual_y_var.get())
        if not np.isnan(manual_x) and not np.isnan(manual_y):
            ax1.plot(manual_x, manual_y, 'o', color='orange', markersize=10, markeredgecolor='black', markeredgewidth=2)
            # Update network structure with manual input
            draw_network_structure(ax3, nn, [manual_x / CANVAS_SIZE, manual_y / CANVAS_SIZE])
        else:
            draw_network_structure(ax3, nn, [0,0]) # Default input if manual is invalid
        
        fig.canvas.draw_idle()


# --- Tkinter GUI Setup ---
root = tk.Tk()
root.title("Python Neural Network Visualization")

# Create main frame
main_frame = ttk.Frame(root, padding="10")
main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
root.columnconfigure(0, weight=1)
root.rowconfigure(0, weight=1)

# Controls Frame
controls_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
controls_frame.grid(row=0, column=0, padx=10, pady=10, sticky=(tk.N, tk.W, tk.E))

# Network Type Selection
ttk.Label(controls_frame, text="Network Type:").grid(row=0, column=0, sticky=tk.W, pady=2)
network_type_var = tk.StringVar(value=list(NETWORK_CONFIGS.keys())[0])
network_type_dropdown = ttk.OptionMenu(controls_frame, network_type_var, network_type_var.get(), *NETWORK_CONFIGS.keys(), command=lambda _: setup_network())
network_type_dropdown.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=2)

train_button = ttk.Button(controls_frame, text="Train Network", command=start_training)
train_button.grid(row=1, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

reset_button = ttk.Button(controls_frame, text="Reset Network", command=reset_gui_and_network)
reset_button.grid(row=2, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

ttk.Label(controls_frame, text="Learning Rate:").grid(row=3, column=0, sticky=tk.W, pady=2)
learning_rate_var = tk.StringVar(value="0.1")
learning_rate_entry = ttk.Entry(controls_frame, textvariable=learning_rate_var, width=10)
learning_rate_entry.grid(row=3, column=1, sticky=(tk.W, tk.E), pady=2)
learning_rate_entry.bind("<Return>", lambda event: setup_network()) # Update on Enter

ttk.Label(controls_frame, text="Epochs:").grid(row=4, column=0, sticky=tk.W, pady=2)
epochs_var = tk.StringVar(value="5000")
epochs_entry = ttk.Entry(controls_frame, textvariable=epochs_var, width=10)
epochs_entry.grid(row=4, column=1, sticky=(tk.W, tk.E), pady=2)

# Manual Input Frame
manual_input_frame = ttk.LabelFrame(controls_frame, text="Test Manual Input", padding="10")
manual_input_frame.grid(row=5, column=0, columnspan=2, padx=5, pady=10, sticky=(tk.W, tk.E))

ttk.Label(manual_input_frame, text="X:").grid(row=0, column=0, sticky=tk.W, pady=2)
manual_x_var = tk.StringVar(value="200")
manual_x_entry = ttk.Entry(manual_input_frame, textvariable=manual_x_var, width=10)
manual_x_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=2)
manual_x_var.trace_add("write", update_manual_prediction_point)

ttk.Label(manual_input_frame, text="Y:").grid(row=1, column=0, sticky=tk.W, pady=2)
manual_y_var = tk.StringVar(value="200")
manual_y_entry = ttk.Entry(manual_input_frame, textvariable=manual_y_var, width=10)
manual_y_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=2)
manual_y_var.trace_add("write", update_manual_prediction_point)

predict_button = ttk.Button(manual_input_frame, text="Predict", command=make_manual_prediction)
predict_button.grid(row=2, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))

ttk.Label(manual_input_frame, text="Prediction:").grid(row=3, column=0, sticky=tk.W, pady=2)
manual_prediction_var = tk.StringVar(value="--")
ttk.Label(manual_input_frame, textvariable=manual_prediction_var, font=('Arial', 10, 'bold')).grid(row=3, column=1, sticky=(tk.W, tk.E), pady=2)


# Matplotlib Figure and Canvas
fig = plt.Figure(figsize=(12, 9)) # Adjusted figure size for 2x2 layout
gs = gridspec.GridSpec(2, 2, figure=fig) # 2 rows, 2 columns

ax1 = fig.add_subplot(gs[0, 0]) # Top-left for Data
ax2 = fig.add_subplot(gs[0, 1]) # Top-right for Metrics
ax3 = fig.add_subplot(gs[1, :]) # Bottom row, spans both columns for Network Structure

plt.tight_layout()

canvas = FigureCanvasTkAgg(fig, master=main_frame)
canvas_widget = canvas.get_tk_widget()
canvas_widget.grid(row=0, column=1, padx=10, pady=10, sticky=(tk.N, tk.S, tk.E, tk.W))

main_frame.columnconfigure(1, weight=1)
main_frame.rowconfigure(0, weight=1)

# Initial setup
setup_network()

root.mainloop()
