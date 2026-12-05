Index DecentralizedOcp::eval_g(const Scalar *inputs_k, const Scalar *states_k,
                               Scalar *res, const Index k)
{
    if (k == _K - 1) return 0;

    const int tid = omp_get_thread_num();
    const auto& model = _model_pool->getModels()[tid];
    auto& data        = _model_pool->getDatas()[tid];

    Map<const VectorXd> q(states_k, nq);
    Map<const VectorXd> v(states_k + nq, nv);   // careful: your original used nv offset
    Map<const VectorXd> a(inputs_k, nv);

    pinocchio::rnea(model, data, q, v, a);

    Index offset = 0;
    Map<VectorXd>(res, nv) = data.tau - Map<const VectorXd>(inputs_k + nq, nv);
    offset += nv;

    if (_trajectory_control) {
        const Motion twist = pinocchio::getFrameVelocity(model, data, _ee_frame_idx, pinocchio::WORLD);
        Map<VectorXd>(res + offset, 6) = (twist - _traj->s_twist(_dt * k)).toVector();
        offset += 6;
    }

    if (k == 0) {
        Map<VectorXd>(res + offset, 2 * nv) =
            Map<const VectorXd>(states_k, 2 * nv) - Map<const VectorXd>(x0, 2 * nv);
    }
    return 0;
}
