(defpackage #:aevral/tests
  (:use #:cl #:fiveam)
  (:export #:run-tests))
(in-package #:aevral/tests)
(def-suite foundation)
(in-suite foundation)
(test vectors
  (is (typep (aevral:double-vector '(1 2 3)) '(vector double-float)))
  (is (equalp #(1d0 2d0) (aevral:double-vector '(1 2))))
  (signals aevral:invalid-data (aevral:double-vector '(1 "bad"))))
(test metric
  (is (= 1.5d0 (aevral:mean-absolute-error '(1 4) '(0 2))))
  (signals aevral:invalid-data (aevral:mean-absolute-error nil nil))
  (signals aevral:invalid-data (aevral:mean-absolute-error '(1) '(1 2))))
(defun run-tests ()
  (unless (run! 'foundation)
    (error "Aevral foundation tests failed")))
