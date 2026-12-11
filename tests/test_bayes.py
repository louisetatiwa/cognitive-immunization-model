from bayes import update_gaussian
import pytest


def test_equal_variance():
    """ Test the update_gaussian function with equal variance
    which means s2= sigma2 and consequently K= 0,5"""
    m=3
    s2=2
    y=6
    sigma2=2
    m_new, s2_new = update_gaussian(m,s2,y,sigma2)
    assert m_new == pytest.approx(0.5*(y+m))
    assert s2_new == pytest.approx(0.5* s2)
          
def test_unequal_variance():
    """Unequal variances, checked against values computed by hand.

    m=0, s2=3, y=4, sigma2=1 -> K = 0.75, m_new = 3, s2_new = 0.75.
    Also catches s2 and sigma2 being swapped in the formula for K.
    """
    m, s2, y, sigma2 = 0, 3, 4, 1
    m_new, s2_new = update_gaussian(m, s2, y, sigma2)
    assert m_new == pytest.approx(3)
    assert s2_new == pytest.approx(0.75)

    