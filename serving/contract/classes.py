"""Request classes and the ceilings that limit them.

A request asks for a class; the class it is served in is the lowest of what it asked for, what its
hospital may ask for and what its model allows, so a request can never raise itself. `URGENT` ranks
highest. A model marked critical may be served as urgent; a routine model at most as routine.
"""

from enum import StrEnum

from serving.contract.cards import Criticality


class RequestClass(StrEnum):
    URGENT = "urgent"
    ROUTINE = "routine"
    BATCH = "batch"


RANK = {RequestClass.URGENT: 0, RequestClass.ROUTINE: 1, RequestClass.BATCH: 2}


def lowest(*classes: RequestClass) -> RequestClass:
    return max(classes, key=RANK.__getitem__)


def model_ceiling(criticality: Criticality) -> RequestClass:
    return RequestClass.URGENT if criticality == Criticality.CRITICAL else RequestClass.ROUTINE
