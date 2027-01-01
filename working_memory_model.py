# VARIABLES 
D = 128
n_channels = 128
freq = 10
brightness = 0.5

TASK_START_1 = 2.0
TASK_END_1 = 3.0
TASK_START_2 = 3.0
TASK_END_2 = 4.0
RECALL_START = 5.0
RECALL_END = 9.0
CYCLE_DELAYS = [0.0, 13.0] # two times when the cycle number remembering-recall starts (1-with nutural, 2-with disturbing vis stim)

rand = np.random.default_rng(seed=0)
T = 10.0 # start of the 
T_0 = 0.0
natural = True
rand = np.random.default_rng(seed = 0)   # regulated randomness for reproducibility
start_flick_time = rand.uniform(0, 10)   # rand.normal(0, variance )

vals = ["TWO", "THREE", "FOUR", "NINE"]
pos = ["POS1", "POS2", "POS3", "POS4"]
keys = pos + vals

vocab = spa.Vocabulary(dimensions=D, max_similarity=0.1)
vocab.populate(';'.join(keys))
vocab.populate('NATURAL')
NATURAL = vocab.parse('NATURAL')
vocab.add(key="NULL", p=np.zeros((D)))




for i in range(4):
    vocab.add(key=f"B{i+1}", p=vocab[f"{pos[i]}"] * vocab[f"{vals[i]}"])

def flicker_signal(t):
    '''fast-changing vis stim'''
    return brightness * (1 + np.sin(2*np.pi*freq*t + 2 * np.random.randn())) / 2 + 0.5 * np.random.randn()
    
def natural_signal(t):
    '''natural vis stim'''
    return 0.1 + 0.05 * np.random.randn() # 0 is best baseline

def flicker_multi(t):
    global T, T_0, natural
    outputs = []

    
    for i in CYCLE_DELAYS:
        in_task = (TASK_START_1 + i) <= t < (TASK_END_2 + i)
        in_recall = (RECALL_START + i) <= t < (RECALL_END + i)
        if in_task:   
            return [0.0] * n_channels

    vec = NATURAL.v
    if t < 10.0:
        amplitude = 0.1 + 0.05 * np.random.randn()
        return vec# * amplitude
    if 0 < t < 10.0:
        outputs.append(natural_signal(t))
        
    if t > (T + T_0):
        T_0 = t
        if natural:
            T = rand.uniform(1, 3)
        else:
            T = rand.uniform(2, 10)
        natural = not natural

    for j in range(n_channels):
        if natural:
            outputs.append(NATURAL.v[j])
            #outputs.append(natural_signal(t))
        else:
            outputs.append(flicker_signal(t))

    if not natural:
        outputs = np.array(outputs)
        outputs /=np.linalg.norm(outputs)

    return outputs 




def delayed_task_input_sequence(t):
    for i in CYCLE_DELAYS:
        if (TASK_START_1 + i) <= t < (TASK_END_1 + i):                   
            return vocab.parse("POS2*THREE") 
        elif (TASK_START_2 + i) <= t < (TASK_END_2 + i):
            return vocab.parse("POS3*FOUR")
    return vocab["NULL"]




def cue_sequence(t):
    ''' Request to recall numbers at each position from 1 to 4, holding each request for 1 second'''
    for i in CYCLE_DELAYS:
        if (RECALL_START + i) <= t < (RECALL_START + 1.0 + i):
            return vocab["POS1"]
        elif (RECALL_START + 1.0 + i) <= t < (RECALL_START + 2.0 + i):
            return vocab["POS2"]
        elif (RECALL_START + 2.0 + i) <= t < (RECALL_START + 3.0 + i):
            return vocab["POS3"]
        elif (RECALL_START + 3.0 + i) <= t < (RECALL_START + 4.0 + i):
            return vocab["POS4"]
    return vocab["NULL"]





# MODEL
model = spa.Network(label = "Scrolling and Working Memory")
with model:
    with nengo.Config(nengo.Ensemble) as cfg:
        cfg[nengo.Ensemble].radius = 2

      
        flicker_node = nengo.Node(lambda t: flicker_multi(t), size_out=n_channels)   # test = nengo.Node([0]*4)

      
        visual = nengo.Node(size_in=n_channels, size_out=n_channels)    
        nengo.Connection(flicker_node, visual)

      
        ens_vis_input = nengo.Ensemble(500, n_channels)  
        nengo.Connection(visual, ens_vis_input)

      
        ens_memory = spa.State(vocab.create_subset(["B1", "B2", "B3", "B4", "NATURAL"]),
                               feedback=1,
                               neurons_per_dimension=200,
                               )

      
        product = nengo.Node(lambda t,x: x[:D]*x[D:], size_in=2*D) 
        nengo.Connection(ens_vis_input, product[:D])
        nengo.Connection(ens_memory.output, product[D:])

      
        similarity = nengo.Ensemble(200, 1, radius = 2)  # where info form working memory and input is compared DOT PRODUCT
        nengo.Connection(product, similarity, 
                         transform = np.ones((1, n_channels)))

      
        scaling = nengo.Node(lambda t,x: x[:D]*x[D:], size_in=2*D)    # where the memory reshapes, 2nd product
        nengo.Connection(similarity, scaling[:D], 
                         function=lambda x: 1 - x,
                         transform=np.ones((n_channels, 1)))

      
        nengo.Connection(ens_vis_input, scaling[D:])

      
        nengo.Connection(scaling, ens_memory.input,
                         transform=1.5)                        # info overwrite

        
        fatigue = nengo.Ensemble(100, 1, intercepts=nengo.dists.Uniform(0.1, 1)) # 
        tau_desired = 4  # seconds
        tau_synapse=0.1
        nengo.Connection(fatigue, fatigue, transform=(1-tau_synapse/tau_desired), synapse=tau_synapse) 
       
        # Increase fatigue whenever visual noise forces the memory to rewrite
        nengo.Connection(similarity, fatigue, 
                         function=lambda x: 1 if x[0]<0.5 else 0, 
                         synapse=tau_synapse
                         ) 
        for ens in ens_memory.all_ensembles:
            nengo.Connection(fatigue, ens.neurons, transform=[[-0.01]] * ens.n_neurons)
        
        
        # DELAYED RECALL TASK
        stimulus = spa.Transcode(delayed_task_input_sequence, output_vocab=vocab)
        nengo.Connection(stimulus.output, ens_vis_input)

        recalled_value = spa.State(vocab.create_subset(['TWO','THREE','FOUR','NINE']))
        cue_input = spa.Transcode(cue_sequence, output_vocab=vocab)

        hrr = spa.algebras.HrrAlgebra()
        unbind = nengo.Node(lambda t,x: hrr.bind(x[:D],hrr.invert(x[D:])), size_in=D*2)
        
        nengo.Connection(ens_memory.output, unbind[:D])
        nengo.Connection(cue_input.output, unbind[D:])
        nengo.Connection(unbind, recalled_value.input)

        print(model.n_neurons)

        
for ens in model.all_ensembles:
    ens.neuron_type=nengo.Direct()
for ens in ens_memory.all_ensembles:
    ens.neuron_type=nengo.LIF()
# fatigue.neuron_type=nengo.LIF()
