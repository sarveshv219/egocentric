import pandas as pd
import re

# Replace 'your_file.txt' with the path to your text file
file_path = 'output.txt'

data = {
    'iteration': [],
    'loss': [],
    'mean_reward': [],
    'mean_episode_length': []
}

with open(file_path, 'r') as file:
    content = file.read()
    
    # Split the content by the separator line
    iterations = content.split('################################################################################')
    
    for iteration in iterations:
        if iteration.strip():  # Ensure it's not empty
            # Extracting data using regex
            iter_match = re.search(r'Learning iteration (\d+)/\d+', iteration)
            loss_match = re.search(r'Depth Encoder Loss: ([\d.]+)', iteration)
            reward_match = re.search(r'Mean reward: ([\-]?[\d.]+)', iteration)
            length_match = re.search(r'Mean episode length: ([\d.]+)', iteration)

            if iter_match and loss_match and reward_match and length_match:
                data['iteration'].append(int(iter_match.group(1)))
                data['loss'].append(float(loss_match.group(1)))
                data['mean_reward'].append(float(reward_match.group(1)))
                data['mean_episode_length'].append(float(length_match.group(1)))

# Creating a DataFrame
df = pd.DataFrame(data)
print(df)


import plotly.graph_objects as go

# Plot Loss
fig = go.Figure()
fig.add_trace(go.Scatter(x=df['iteration'], y=df['loss'], mode='lines+markers', name='Loss'))
fig.add_trace(go.Scatter(x=df['iteration'], y=df['mean_reward'], mode='lines+markers', name='Mean Reward'))

# Update layout
fig.update_layout(title='Loss and Mean Reward over Iterations',
                  xaxis_title='Iteration',
                  yaxis_title='Value',
                  legend_title='Metrics')

# Show the plot
fig.show()
