import torch
import torch.nn as nn
import sys
import torchvision
import torch.optim as optim

class RecurrentDepthBackbone(nn.Module):
    def __init__(self, base_backbone, env_cfg, use_prop =True) -> None:
        super().__init__()
        activation = nn.ELU()
        last_activation = nn.Tanh()
        self.base_backbone = base_backbone
        if use_prop:
            self.lin_size = 32+env_cfg.env.n_proprio
            self.out_size = 32+2
        else : 
            self.lin_size = 32
            self.out_size = 32
        if env_cfg == None:
            self.combination_mlp = nn.Sequential(
                                    nn.Linear(32 + 53, 128),
                                    activation,
                                    nn.Linear(128, 32)
                                )
        else:
            # print(self.lin_size, self.out_size)
            self.combination_mlp = nn.Sequential(
                                        nn.Linear(self.lin_size, 128),
                                        activation,
                                        nn.Linear(128, 32)
                                    )
        self.rnn = nn.GRU(input_size=32, hidden_size=512, batch_first=True)
        self.output_mlp = nn.Sequential(
                                nn.Linear(512, self.out_size),
                                last_activation
                            )
        self.hidden_states = None

    def forward(self, depth_image, proprioception = None):
        depth_image = self.base_backbone(depth_image)
        if proprioception is None: 
            depth_latent = self.combination_mlp(depth_image)
        else :
            depth_latent = self.combination_mlp(torch.cat((depth_image, proprioception), dim=-1))
        # depth_latent = self.base_backbone(depth_image)
        depth_latent, self.hidden_states = self.rnn(depth_latent[:, None, :], self.hidden_states)
        depth_latent = self.output_mlp(depth_latent.squeeze(1))
        
        return depth_latent

    def detach_hidden_states(self):
        self.hidden_states = self.hidden_states.detach().clone()


class DepthOnlyFCBackbone58x87(nn.Module):
    def __init__(self, prop_dim, scandots_output_dim, hidden_state_dim, output_activation=None, num_frames=1):
        super().__init__()

        self.num_frames = num_frames
        activation = nn.ELU()
        self.image_compression = nn.Sequential(
            # [1, 58, 87]
            nn.Conv2d(in_channels=self.num_frames, out_channels=32, kernel_size=5),
            # [32, 54, 83]
            nn.MaxPool2d(kernel_size=2, stride=2),
            # [32, 27, 41]
            activation,
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            activation,
            nn.Flatten(),
            # [32, 25, 39]
            nn.Linear(64 * 25 * 39, 128),
            activation,
            nn.Linear(128, scandots_output_dim)
        )

        if output_activation == "tanh":
            self.output_activation = nn.Tanh()
        else:
            self.output_activation = activation

    def forward(self, images: torch.Tensor):
        images_compressed = self.image_compression(images.unsqueeze(1))
        latent = self.output_activation(images_compressed)

        return latent
    
class DepthEncoder(nn.Module):
    def __init__(self, input_channels, output_size):
        super(DepthEncoder, self).__init__()
        activation = nn.ELU()

        ####### CNN ENCODER #######
        self.image_compression = nn.Sequential(
            # [1, 58, 87]
            nn.Conv2d(1, out_channels=32, kernel_size=5),
            # [32, 54, 83]
            nn.MaxPool2d(kernel_size=2, stride=2),
            # [32, 27, 41]
            activation,
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            activation,
            nn.Flatten(),
            # [32, 25, 39]
            nn.Linear(64 * 25 * 39, 128),
            activation,
            nn.Linear(128, 32)
        )

        ####### GRU ######
        self.gru = nn.GRU(input_size=32, # Flattened spatial size
                          hidden_size=512,  # GRU hidden state sizes
                          num_layers=2,     # Number of GRU layers
                          batch_first=True)  # Input: (batch_size, seq_length, input_size)

        ###### OUTPUT MLP #######
        self.output_mlp = nn.Sequential(
                                        nn.Linear(512, 256),
                                        nn.ELU(),
                                        nn.Linear(256, 124),
                                        nn.ELU(),
                                        nn.Linear(124, 32),
                                        # nn.Tanh(),
                                        # nn.Linear(64, 32),
                                        nn.Tanh()

                                    )
        
        self.hidden = None
        
        
    def forward(self, depth_image, hidden=None): 
        # print(depth_image.shape)
        if hidden is None:
            hidden = self.hidden

        batch_size, seq_length, x_dim, y_dim = depth_image.shape

        cnn_out = []
        for i in range(seq_length):
            cnn_out.append(self.image_compression(depth_image[:, i:i+1, :, :]))  # Apply CNN on each sequence frame (shape [batch_size, 1, x, y])
        cnn_out = torch.stack(cnn_out, dim=1)  # [batch_size, seq_length, cnn_out]

        # print("###")
        
        depth_latent, self.hidden = self.gru(cnn_out, hidden)
        # print(depth_latent.shape)
        # print(self.hidden.shape)
        last_output = depth_latent[:, -1, :]
        depth_latent = self.output_mlp(last_output)
        return depth_latent
    
    def update(self, depth_image, target_latents, hidden=None):
        criterion = nn.MSELoss()  # Mean Squared Error for regression
        optimizer = optim.Adam(self.parameters(), lr=0.00008)
        # print("depth image size", depth_image.shape)
        # print("tagets size", target_latents.shape)
        # Example input (random data)
        # x = torch.randn(batch_size, sequence_length, input_size)
        # target = torch.randn(batch_size, output_size)

        # Initial hidden state
        # h0 = torch.zeros(num_layers, batch_size, hidden_size)

        # Forward pass
        batch_size, seq_length, x_dim, y_dim = depth_image.shape

        # Apply CNN to each frame in the sequence
        cnn_out = []
        for i in range(seq_length):
            cnn_out.append(self.image_compression(depth_image[:, i:i+1, :, :]))  # Apply CNN on each sequence frame (shape [batch_size, 1, x, y])
        cnn_out = torch.stack(cnn_out, dim=1)  # [batch_size, seq_length, cnn_out]
        # print("cnn outputs size", cnn_out.shape)

        h = hidden if hidden==None else hidden.detach()
        gru_out, _ = self.gru(cnn_out, h) # DETACH REQUIRED? # [batch_size, seq_length, hidden_size]
        # print("gru size", gru_out.shape)
        output = self.output_mlp(gru_out)  # [batch_size, output_size]
        # print("output shape", output.shape)
        # print(output.shape)
        # Calculate loss
        loss = criterion(output, target_latents)

        # Backward pass (computing gradients)
        loss.backward()

        # Update parameters
        optimizer.step()
        return loss

