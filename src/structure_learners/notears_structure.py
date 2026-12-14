import numpy as np
import torch 
import torch.nn as nn
import torch.nn.functional as F

class NotearsMLP(nn.Module):
    def __init__(self, 
                 dims, 
                  activation = 'sigmoid', 
                  bias = True,
                  dtype = torch.float64) -> None:
        super(NotearsMLP, self).__init__()
        assert len(dims) >= 2 and dims[-1] == 1, "Invalid dimension size or output dimension."
        self.d = dims[0]
        self.d1 = dims[1]
        self.dims = dims
        self.depth = len(dims)
        self.bias = bias
        self.dtype = dtype
        self.layerlist = nn.ModuleList()
        self.sigmoid = nn.Sigmoid()
        self._create_layerlist()
        self.init_layer0_weights_and_biases()
        
        if activation == 'sigmoid':
            self.activation = torch.sigmoid
        elif activation == 'relu':
            self.activation = F.relu
        else:
            raise ValueError("Invalid activation function.")
        
        for i, layer in enumerate(self.layerlist[0]):
            layer.weight.register_hook(self.make_hook_function(i))

        
    @torch.no_grad()
    def init_layer0_weights_and_biases(self):    
        for i,layer in enumerate(self.layerlist[0]):
            nn.init.zeros_(layer.weight[:,i])
            if self.bias:
                nn.init.zeros_(layer.bias)

    def _create_layerlist(self):

        for i in range(0, self.depth - 1):
            layers = nn.ModuleList([nn.Linear(self.dims[i], self.dims[i + 1], bias=self.bias, dtype= self.dtype) for _ in range(self.d)])
            self.layerlist.append(layers)

    @staticmethod
    def make_hook_function(column_idx):
        def hook_function(grad):
            grad_clone = grad.clone()
            grad_clone[:, column_idx] = 0.0  # Zero out the specific column's gradient
            return grad_clone
        return hook_function
    
    def l2_reg(self):
        """Take 2-norm-squared of all parameters"""
        reg = 0.
        for layer in self.layerlist:
            for l in layer:
                reg += torch.sum(l.weight ** 2)
                if self.bias:
                    reg += torch.sum(l.bias ** 2)
        return reg

    def fc1_l1_reg(self):
        """Take l1 norm of fc1 weight"""
        reg = 0.
        for l in self.layerlist[0]:
            reg+=torch.sum(torch.abs(l.weight))
        return reg

    def forward(self,x):
        output = []
        binary = torch.all((x == 0) | (x == 1))
        for i in range(self.d):
            x_copy = x.clone()
            for j in range(self.depth-1): # [d, 40, 1] depth = 3, j = 0,1
                x_copy = self.layerlist[j][i](x_copy)
                if j < self.depth - 2:
                    x_copy = self.activation(x_copy)
            if binary:
                x_copy = self.sigmoid(x_copy)
            output.append(x_copy)
        return torch.cat(output, dim=1)

    def adj(self):
        return self.fc1_to_adj_diff()

    def fc1_to_adj_diff(self):
        A = torch.zeros(self.d, self.d, dtype=self.dtype, device=self.layerlist[0][0].weight.device)
        for i in range(self.d):
            A[:, i] = torch.sum(self.layerlist[0][i].weight ** 2, dim=0)
        return torch.sqrt(A + 1e-16)
    
    @torch.no_grad()
    def fc1_to_adj(self):
        return self.fc1_to_adj_diff().cpu().numpy()
    

