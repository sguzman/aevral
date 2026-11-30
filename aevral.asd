(asdf:defsystem "aevral"
  :description "CPU-only forecasting laboratory (migration foundation)"
  :version "0.1.0"
  :serial t
  :components ((:file "lisp/package") (:file "lisp/core") (:file "lisp/numeric") (:file "lisp/adam") (:file "lisp/dense") (:file "lisp/dense-artifact") (:file "lisp/dense-batch") (:file "lisp/recurrent") (:file "lisp/convolution") (:file "lisp/attention") (:file "lisp/patch-encoder") (:file "lisp/residual") (:file "lisp/seq2seq") (:file "lisp/state-mixture") (:file "lisp/structured") (:file "lisp/objectives") (:file "lisp/training-order") (:file "lisp/strategy") (:file "lisp/optimization") (:file "lisp/registry") (:file "lisp/stat-linalg") (:file "lisp/autoreg") (:file "lisp/smoothing") (:file "lisp/markov"))
  :in-order-to ((asdf:test-op (asdf:test-op "aevral/tests"))))

(asdf:defsystem "aevral/tests"
  :depends-on ("aevral" "fiveam")
  :serial t
  :components ((:file "lisp/tests"))
  :perform (asdf:test-op (op system)
             (declare (ignore op system))
             (uiop:symbol-call :aevral/tests :run-tests)))
