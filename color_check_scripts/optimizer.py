import torch
import numpy as np
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from botorch.utils.transforms import unnormalize
from botorch.utils.sampling import draw_sobol_samples
from botorch.optim.optimize import optimize_acqf
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
from botorch.acquisition.multi_objective.monte_carlo import qExpectedHypervolumeImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.fit import fit_gpytorch_mll


# Mulitobjective Optimzer
class MOBO_Optimizer:

    def __init__(self, problem_dim, num_objs, num_initial_samples = 5, num_iterations = 20, seed = 1, batch_size = 1, num_restart = 10, raw_samples = 2048, mc_samples = 512) -> None:
        
        # find errors
        if num_initial_samples < 1:
            raise Exception("Optimizer needs at least one initial sample (initial_samples > 0)")
        if problem_dim < 1:
            raise Exception("Problem dimension must be at least one")
        if num_objs < 1:
            raise Exception("Num objectives needs to be at least one")

        # CUDA or CPU device
        self.__tkwargs = {"dtype": torch.double, "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),}
        self.__device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Constants
        self.__seed = seed # random seed
        self.__num_initial_samples = num_initial_samples
        self.__num_iterations = num_iterations # Number of optimization iterations
        self.__batch_size = batch_size # Number of design parameter points to query at next iteration
        self.__num_restart = num_restart # Used for the acquisition function number of restarts in optimization
        self.__raw_samples = raw_samples # Durch höhere RawSamples kein OptimierungsFehler (Optimization failed within `scipy.optimize.minimize` with status 1.')
        self.__mc_samples = mc_samples # Number of samples to approximate acquisition function
        self.__problem_dim = problem_dim #dimension of the parameters xi
        self.__num_objs = num_objs #dimension of the objectives y

        # Reference point in objective function space
        self.__ref_point = torch.tensor([-1. for _ in range(self.__num_objs)]).to(self.__device)
        # Design parameter bounds
        self.__problem_bounds = torch.zeros(2, self.__problem_dim, **self.__tkwargs)
        self.__problem_bounds[1] = 1

        # set random seed an create initial samples
        torch.manual_seed(seed)
        self.__train_x_qehvi = draw_sobol_samples(bounds=self.__problem_bounds, n=1, q=self.__num_initial_samples, seed=torch.randint(1000000, (1,)).item()).squeeze(0)
        self.__initial_sample_feedback = []
        # iteration counter starts at 0
        self.__iteration = 0
        self.__train_obj_qehvi = []
        self.__model_qehvi = None
        self.__mll_qehvi = None



    def get_parameter_suggestion(self, feedback):

        # find errors
        if self.__iteration >= self.__num_iterations + self.__num_initial_samples:
            raise Exception("Optimizer has no more suggestion as max iterations is reached (set num_iterations when creating the Optimizer object)")
        if len(feedback) != self.__num_objs and self.__iteration > 0:
            raise Exception(f"feedback must be a float list of size {self.__num_objs} not {len(feedback)} with numbers between -1 and 1")

        # increment iteration counter
        self.__iteration += 1

        if self.__iteration == 1:
            # first iteration, no feedback needed yet, as no parameters where suggested sofar
            # suggest the first initial sample
            return self.__train_x_qehvi[0]
        
        if self.__iteration <= self.__num_initial_samples+1:
            # still in initial samples (but not first sample), feedback from last suggestion ist stored
            self.__initial_sample_feedback.append(torch.tensor(feedback, dtype=torch.float64).to(self.__device))
            # if there are more initial samples suggest the next one
            if self.__iteration < self.__num_initial_samples+1:
                return self.__train_x_qehvi[self.__iteration-1]
        
        if self.__iteration == self.__num_initial_samples+1:
            # After all initial samples got feedback, initialize the optimizer
            self.__train_obj_qehvi = torch.tensor(np.array([item.cpu().detach().numpy() for item in self.__initial_sample_feedback], dtype=np.float64)).to(self.__device)
            self.__model_qehvi = SingleTaskGP(self.__train_x_qehvi, self.__train_obj_qehvi, outcome_transform=Standardize(m=self.__train_obj_qehvi.shape[-1]))
            self.__mll_qehvi, self.__model_qehvi = self.__initialize_model(self.__train_x_qehvi, self.__train_obj_qehvi)

        if self.__iteration > self.__num_initial_samples+1:
            # store feedback from the last suggestion
            new_obj_qehvi = torch.tensor(feedback, dtype=torch.float64).to(self.__device)
            # Update training points
            self.__train_x_qehvi = torch.cat([self.__train_x_qehvi, self.__new_x_qehvi[0].unsqueeze(0)])
            self.__train_obj_qehvi = torch.cat([self.__train_obj_qehvi, new_obj_qehvi.unsqueeze(0)])
            # update model
            self.__mll_qehvi, self.__model_qehvi = self.__initialize_model(self.__train_x_qehvi, self.__train_obj_qehvi)

        # Fit Models
        fit_gpytorch_mll(self.__mll_qehvi)
        # Optimize acquisition functions and get new observations
        self.__optimize_qehvi()
        # return new suggestion
        return self.__new_x_qehvi[0].cpu().numpy()
    
    def __initialize_model(self, train_x, train_obj):
        # define models for objective and constraint
        model = SingleTaskGP(train_x, train_obj, outcome_transform=Standardize(m=train_obj.shape[-1]))
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        return mll, model

    def __optimize_qehvi(self):
        # Define qEI acquisition modules using QMC sampler
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([self.__mc_samples]), seed = self.__seed)
        # partition non-dominated space into disjoint rectangles
        partitioning = NondominatedPartitioning(ref_point = self.__ref_point, Y = self.__train_obj_qehvi)
        acq_func = qExpectedHypervolumeImprovement(
            model = self.__model_qehvi,
            ref_point = self.__ref_point.tolist(),  # use known reference point
            partitioning = partitioning,
            sampler = sampler,
        )
        # optimize
        candidates, _ = optimize_acqf(
            acq_function = acq_func,
            bounds = self.__problem_bounds,
            q = self.__batch_size,
            num_restarts = self.__num_restart,
            raw_samples = self.__raw_samples,  # used for intialization heuristic
            options = {"batch_limit": 5, "maxiter": 200, "nonnegative": True}, # maxiter: 200
            sequential = True,
        )
        # observe new values
        self.__new_x_qehvi = unnormalize(candidates.detach(), bounds = self.__problem_bounds)


    # get the optimizer properties as a dict
    @property
    def options_dict(self):
        return {
            "seed": self.__seed,
            "num_initial_samples": self.__num_initial_samples,
            "num_iterations": self.__num_iterations,
            "batch_size": self.__batch_size,
            "num_restart": self.__num_restart,
            "raw_samples": self.__raw_samples,
            "mc_samples": self.__mc_samples
        }

    # get the current iteration number
    @property
    def current_iteration(self):
        return self.__iteration
    
    # get the total number of iterations
    @property
    def num_iterations(self):
        return self.__num_iterations + self.__num_initial_samples
    
    # returns True if the optimizer is finished
    @property
    def final_iteration_reached(self):
        return self.__iteration >= self.__num_iterations + self.__num_initial_samples

    # increases the iteration by one without suggesting new values
    def increase_iteration(self):
        self.__iteration += 1



if __name__ == "__main__":
    print("testing optimizer")

    # initialize optimizer
    optimizer = MOBO_Optimizer(problem_dim= 4, num_objs=3, num_initial_samples=5, num_iterations=20, seed=1, batch_size=2, num_restart=1, raw_samples=512, mc_samples=64)
    
    # get first suggestion (no feddback needed yet)
    suggestion = optimizer.get_parameter_suggestion([])
    print("The suggestion is: ", suggestion)

    # get the next suggestion by passing the feedback for the last suggestion
    # the new suggestion will be calculated based an the users feedback so far
    # only the first initial samples are fixed and not calculated. They are determined by random seed
    while not optimizer.final_iteration_reached:
        suggestion = optimizer.get_parameter_suggestion(feedback = [0.1,0.2,0.3,0.4])
        print("The suggestion is: ", suggestion)
