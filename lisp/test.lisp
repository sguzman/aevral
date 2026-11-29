(require :asdf)
(asdf:load-asd (merge-pathnames "../aevral.asd" *load-truename*))
(asdf:test-system "aevral")
(format t "~&Aevral Lisp foundation passed.~%")
