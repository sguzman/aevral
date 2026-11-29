(defpackage #:aevral
  (:use #:cl)
  (:export #:predict #:fit-model #:mean-absolute-error #:double-vector
           #:invalid-data #:make-rng64 #:rng-next #:make-adam #:adam-begin #:adam-update #:adam-finish
           #:make-dense #:dense-parameters #:dense-gradients #:dense-adam-step #:dense-sgd-step #:adam-set-lr #:dense-batch-step #:dense-to-bytes #:dense-from-bytes #:read-dense-file #:write-dense-file #:make-recurrent #:recurrent-parameters #:recurrent-gradients #:recurrent-adam-step #:recurrent-sgd-step #:make-temporal #:temporal-parameters #:temporal-gradients #:temporal-adam-step #:temporal-sgd-step #:make-attention #:attention-parameters #:attention-gradients #:attention-adam-step #:attention-sgd-step #:make-patch-encoder #:patch-encoder-parameters #:patch-encoder-gradients #:patch-encoder-step #:make-residual-mlp #:residual-parameters #:residual-gradients #:residual-step #:make-seq2seq #:seq2seq-parameters #:seq2seq-gradients #:seq2seq-step #:make-state-space #:state-space-parameters #:state-space-gradients #:state-space-step #:make-mixture #:mixture-parameters #:mixture-gradients #:mixture-step))
(in-package #:aevral)
