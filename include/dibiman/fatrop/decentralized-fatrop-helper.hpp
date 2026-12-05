#pragma once

#include "dibiman/utils/utils.hpp"
#include "dibiman/utils/trajectory-generation.hpp"
#include "pinocchio/algorithm/model.hpp"
#include "pinocchio/algorithm/parallel/rnea.hpp"

namespace dibiman {

struct DecentralizedFatropHelper
{
    static constexpr int twist_t = 6;
    fatrop::Scalar _dt;
    fatrop::Index _K;

    int nx;
    int nu;

    int nq;
    int nv;

    pinocchio::FrameIndex _ee_frame_idx;
    pinocchio::Model _model;
    pinocchio::Data _data;

    std::unique_ptr<pinocchio::ModelPool> _model_pool;
    std::vector<SpatialTwistDerivatives> _twist_derivatives_pool;

    std::vector<pinocchio::Motion> _twist_pool;
    std::vector<RNEASecondOrderDerivatives> _rnea_derivatives_pool; // unused as it takes too long

    Eigen::VectorXd xref;
    Eigen::VectorXd uref;

    Eigen::VectorXd x0;
    //Eigen::VectorXd v_0;

    /* written into outside initializer */
    OcpCosts _qcost;
    bool _warm = false;

    std::vector<Eigen::VectorXd> _warm_u;
    std::vector<Eigen::VectorXd> _warm_x;

    bool _trajectory_control = false;
    std::shared_ptr<TrajectoryGenerator> _traj;

    void initData(
            const pinocchio::Model &, 
            const std::string &,
            const int &,
            const int & = -1);

    DecentralizedFatropHelper() = default;

};
}

