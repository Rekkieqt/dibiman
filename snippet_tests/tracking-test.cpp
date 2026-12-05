    /* _________________ Comparison of returned vs expected _________________ */

    std::vector<pinocchio::Motion> twist_ref_list, twist_real_list;
    for (int k = 0; k < horizon; ++k)
    {
        pinocchio::Motion ref_twist = man.traj->s_twist(k * dt);
        twist_ref_list.push_back(ref_twist);
        // std::cout << "ref: " << ref_twist << "\n\n";
    }
    tau = man.solve(x);
    const auto & info = man.ip_data->info();
    for (int k = 0; k < horizon; ++k)
    {
        assert(man.ip_data);
        assert(horizon <= info.dims.K);
        const fatrop::VecRealView & xsol = man.ip_data->current_iterate().primal_x();
        assert(xsol.m() == info.number_of_primal_variables);
        const fatrop::Scalar *xs = xsol.data() + info.offsets_primal_x[k];
        Eigen::VectorXd _xsol(2 * model.nv);
        std::memcpy(_xsol.data(), xs, (size_t)man.ocp->nx * sizeof(fatrop::Scalar));
        // for (int i = 0; i < (2*model.nv); ++i) _xsol[i] = xs[i];
        pinocchio::forwardKinematics(model, data, _xsol.head(model.nq), _xsol.tail(model.nv));
        pinocchio::Motion real_twist = pinocchio::getFrameVelocity(model, data, ee_idx, pinocchio::WORLD);
        twist_real_list.push_back(real_twist);
        // std::cout << "real: " << real_twist << "\n\n";
    }

    for (int k = 0; k < horizon; ++k)
    {
        pinocchio::Motion diff = twist_real_list[k] - twist_real_list[k];
        // std::cout << "diff: " << diff.toVector().norm() << "\n\n";
    }

