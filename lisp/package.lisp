(defpackage #:aevral
  (:use #:cl)
  (:export #:predict #:fit-model #:mean-absolute-error #:double-vector
           #:invalid-data #:make-rng64 #:rng-next #:make-adam #:adam-begin #:adam-update #:adam-finish
           #:make-dense #:dense-parameters #:dense-gradients #:dense-adam-step #:dense-sgd-step))
(in-package #:aevral)
