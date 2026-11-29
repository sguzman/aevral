(in-package #:aevral)

(define-condition invalid-data (error)
  ((reason :initarg :reason :reader invalid-data-reason))
  (:report (lambda (condition stream)
             (format stream "Invalid data: ~A" (invalid-data-reason condition)))))

(defun double-vector (sequence)
  "Copy numeric input to a specialized double-float vector."
  (map '(vector double-float) (lambda (x)
                                (unless (realp x)
                                  (error 'invalid-data :reason "non-real input"))
                                (let ((v (coerce x 'double-float)))
                                  (unless (and (not (sb-ext:float-nan-p v))
                                               (not (sb-ext:float-infinity-p v)))
                                    (error 'invalid-data :reason "nonfinite input"))
                                  v))
       sequence))

(defgeneric predict (model observations)
  (:documentation "Predict using an already fitted model; no outcome access."))

(defgeneric fit-model (model dataset)
  (:documentation "Fit a model using the explicit training dataset only."))

(defun mean-absolute-error (predictions targets)
  (let ((p (double-vector predictions)) (y (double-vector targets)))
    (unless (and (plusp (length p)) (= (length p) (length y)))
      (error 'invalid-data :reason "empty or mismatched score vectors"))
    (/ (loop for a across p for b across y sum (abs (- a b)) into s
             finally (return s))
       (length p))))
