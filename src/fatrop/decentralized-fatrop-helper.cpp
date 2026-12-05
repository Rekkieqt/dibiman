#include "dibiman/fatrop/decentralized-fatrop-helper.hpp"

namespace dibiman {

void
DecentralizedFatropHelper::initData(const pinocchio::Model & model,
                                    const std::string & ee_frame_str,
                                    const int & K,
                                    const int & n_threads)
{
    _model = model;
    _data = pinocchio::Data(_model);

    nq = _model.nq;
    nv = _model.nv;

    nx = nq + nv;
    nu = 2 * nv; // u = [a, tau]^T

    xref.resize(nx);
    xref.setZero();
    uref.resize(nu); // only tau is used
    uref.setZero();
    x0.resize(nx);
    x0.setZero();

    _qcost.x_k = 1;
    _qcost.u_k = 1;
    _qcost.x_K = 10;

    _dt = 0.05;
    _K = K;

    _warm_u.reserve(_K - 1);
    _warm_x.reserve(_K);

    for (int k = 0; k < _K; ++k)
    {
        _warm_x.emplace_back(nx);
        if (k < _K - 1) _warm_u.emplace_back(nu);
    }

    if (n_threads == -1) return;

    _model_pool = std::make_unique<pinocchio::ModelPool>(_model, n_threads);
    _ee_frame_idx = _model.getFrameId(ee_frame_str);

    for (int i = 0; i < n_threads; ++i)
    {
        _twist_derivatives_pool.emplace_back(nv);
        _rnea_derivatives_pool.emplace_back(nv);
        _twist_pool.emplace_back();
    }
}
}


