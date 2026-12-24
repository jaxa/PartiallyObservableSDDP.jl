############################################################################################
#                              COST FUNCTION                                               #
############################################################################################

"""
    CostFunction

Abstract type that represents a scalar-valued function that accepts a state and control
at a single knot point.
"""
abstract type CostFunction <: ScalarFunction end

