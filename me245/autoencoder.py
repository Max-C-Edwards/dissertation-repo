import torch.nn as nn
import config
'''
The autoencoder class was developed using the help of a tutorial: https://www.youtube.com/watch?v=zp8clK9yCro&t=214s and https://www.youtube.com/watch?v=VVDHU_TWwUg
It only was used to establish syntax and theory in regarding the coding side of pytorch. I still had to change this section with my own theory and found syntax to the project.
'''
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__() # required to initialize the parent class that is nn to use its functions
        
        #Define the NN layers for the autoencoder
        '''
        each window is 15 trading days (three trading weeks) and each day has 14 features extracted from it
        So the linear layer also known as the input layer will be condensing our input features into the NN
        15 days * 14 features = 210 values enter the neural network for each window

        As the hidden layers use a tanh function they will only output values between 1 and -1, which is suitable for normalized datasets
        '''
        window_input_size_second_layer = config.WINDOW_INPUT_SIZE // 5
        
        window_input_size_third_layer = window_input_size_second_layer // 2
        #Define the encoder:
        self.encoder = nn.Sequential(
            nn.Linear(config.WINDOW_INPUT_SIZE, window_input_size_second_layer),#input layer so 210 represents the total values in a window (15 days * 14 features) and 42 represents the vector it gets compressed into for the next input space
            nn.Tanh(),#activation function
            nn.Linear(window_input_size_second_layer, window_input_size_third_layer),#hidden layer
            nn.Tanh()#activation function at this point each 15 day window has been compressed into 21 values (the bottleneck)
            #Don't use the ReLU to allow negative values from the normalization. If I used ReLU function there will be no negative values to return so it will destroy performance.
            #You should use Tanh as it maps the values between -1 and 1 which is slightly smaller scale than a normalized dataset but still would get the model to learn the fundamental patterns. Using a adjusted scale.
        )
        
        #For the decoder it needs to do the reverse operations of the encoder to recreate the dataset
        self.decoder = nn.Sequential(
            nn.Linear(window_input_size_third_layer, window_input_size_second_layer),#hidden layer
            nn.Tanh(),
            nn.Linear(window_input_size_second_layer, config.WINDOW_INPUT_SIZE)#output layer and no activation function required as the raw output should be the normalized values limiting it between 1 and -1 would skew the MSEs evaluation of the output
        )  
        
    def forward(self,input_for_neuron):
        encoded = self.encoder(input_for_neuron)
        decoded = self.decoder(encoded)
        return decoded
    