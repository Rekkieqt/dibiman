#include "dibiman/utils/utils.hpp"

namespace dibiman {

    OcpCosts::OcpCosts() :
            x_k(1),
            q_k(1),
            v_k(1),
            u_k(1),
            x_K(5),
            v_K(5)
        {}

    SpatialTwistDerivatives::SpatialTwistDerivatives(const int & nv) :
            dq(6, nv),
            dv(6, nv)
        {}

    void SpatialTwistDerivatives::setZero(void)
    {
        dq.setZero();
        dv.setZero();
    }

    RNEASecondOrderDerivatives::RNEASecondOrderDerivatives(const int nv) :
        qq(nv, nv),
        qv(nv, nv),
        vv(nv, nv),
        aq(nv, nv)
    {}

    void RNEASecondOrderDerivatives::setZero(void)
    {
        qq.setZero();
        qv.setZero();
        vv.setZero();
        aq.setZero();
    }

    armTargetParams::armTargetParams(int nv) : 
        x0(nv + nv),
        xref(nv + nv),
        uref(nv)
    {}
}
