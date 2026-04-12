#include "tracking_manager.h"
#include "voxel_map.hpp"
#include <iostream>

namespace slam_cam
{
namespace
{

int FindTimestampIndex(const std::vector<double> &timestamps, const double timestamp)
{
  for(int i = static_cast<int>(timestamps.size()) - 1; i >= 0; --i)
  {
    if(timestamp == timestamps[i])
    {
      return i;
    }
    if(timestamp > timestamps[i])
    {
      break;
    }
  }
  return -1;
}

void UpdateLandmarkEstimate(
  const std::vector<OctoTree*> &landmark_octoptrs,
  const std::vector<double> &landmark_weights,
  const std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> &landmark_pws,
  bool &freeze_flag,
  Eigen::Vector3d &landmark_pw,
  bool &has_landmark,
  int &landmark_nums)
{
  if(freeze_flag || landmark_pws.empty())
  {
    return;
  }

  if(landmark_pws.size() == 1)
  {
    landmark_pw = landmark_pws[0];
    has_landmark = true;
    landmark_nums = 1;
    return;
  }

  const int N = static_cast<int>(landmark_octoptrs.size());
  bool ok_ptr{true};
  bool ok_p3d{false};
  Eigen::Vector3d v = Eigen::Vector3d::Zero();
  Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
  double weight_sum{0.};
  for(int i=1; i<N; i++)
  {
    if(landmark_octoptrs[i] != landmark_octoptrs[0])
    {
      ok_ptr = false;
      break;
    }
  }
  for(int i=0; i<N; i++)
  {
    v += landmark_weights[i] * landmark_pws[i];
    P += landmark_weights[i] * landmark_pws[i] * landmark_pws[i].transpose();
    weight_sum += landmark_weights[i];
  }
  Eigen::Vector3d center = v/weight_sum;
  Eigen::Matrix3d cov = P/weight_sum - center*center.transpose();
  double std = std::sqrt(cov(0,0)+cov(1,1)+cov(2,2));
  if(std < landmark_octoptrs[0]->quater_length)
  {
    ok_p3d = true;
  }
  if(ok_ptr && ok_p3d)
  {
    landmark_pw = center;
    has_landmark = true;
    landmark_nums = N;
    if(Tracking::landmark_freeze_num_>0 && landmark_nums>=Tracking::landmark_freeze_num_)
    {
      freeze_flag = true;
    }
  }
  else
  {
    has_landmark = false;
    landmark_nums = 0;
  }
}

} // namespace

int Tracking::landmark_freeze_num_{-1};

void Tracking::CopyTo(Tracking &tracking) const
{
  if(this == &tracking)
  {
    return;
  }
  std::scoped_lock lock(mtx_, tracking.mtx_);
  tracking.id_ = id_;
  tracking.uvs_ = uvs_;
  tracking.bearings_ = bearings_;
  tracking.timestamps_ = timestamps_;
  tracking.to_delete_ = to_delete_;
  tracking.landmark_timestamps_ = landmark_timestamps_;
  tracking.landmark_uvs_ = landmark_uvs_;
  tracking.landmark_bearings_ = landmark_bearings_;
  tracking.landmark_pws_ = landmark_pws_;
  tracking.landmark_octoptrs_ = landmark_octoptrs_;
  tracking.landmark_weights_ = landmark_weights_;
  tracking.landmark_pw_ = landmark_pw_;
  tracking.freeze_flag_ = freeze_flag_;
  tracking.has_landmark_ = has_landmark_;
  tracking.landmark_nums_ = landmark_nums_;
  tracking.landmark_timestamps_mid_ = landmark_timestamps_mid_;
  tracking.landmark_uvs_mid_ = landmark_uvs_mid_;
  tracking.landmark_bearings_mid_ = landmark_bearings_mid_;
  tracking.landmark_pws_mid_ = landmark_pws_mid_;
  tracking.landmark_octoptrs_mid_ = landmark_octoptrs_mid_;
  tracking.landmark_weights_mid_ = landmark_weights_mid_;
  tracking.landmark_pw_mid_ = landmark_pw_mid_;
  tracking.freeze_flag_mid_ = freeze_flag_mid_;
  tracking.has_landmark_mid_ = has_landmark_mid_;
  tracking.landmark_nums_mid_ = landmark_nums_mid_;
}

void Tracking::AddMeasurement(double timestamp, const Eigen::Vector2d &uv_dist, const Eigen::Vector3d &bearing)
{
  std::lock_guard<std::mutex> lock(mtx_);
  uvs_.push_back(uv_dist);
  bearings_.push_back(bearing);
  timestamps_.push_back(timestamp);
}

bool Tracking::EmptyMeasurements() const
{
  std::lock_guard<std::mutex> lock(mtx_);
  return timestamps_.empty();
}

bool Tracking::GetMeasurement(double timestamp, TrackingMeasurement &measurement) const
{
  std::lock_guard<std::mutex> lock(mtx_);
  const int idx = FindTimestampIndex(timestamps_, timestamp);
  if(idx < 0)
  {
    return false;
  }
  measurement.timestamp = timestamps_[idx];
  measurement.uv = uvs_[idx];
  measurement.bearing = bearings_[idx];
  return true;
}

bool Tracking::RemoveOlderMeasurementsAndCheckEmpty(const double timestamp)
{
  std::lock_guard<std::mutex> lock(mtx_);
  assert(timestamps_.size() == uvs_.size());
  assert(timestamps_.size() == bearings_.size());

  auto it1 = timestamps_.begin();
  auto it2 = uvs_.begin();
  auto it3 = bearings_.begin();

  while (it1 != timestamps_.end())
  {
    if (*it1 <= timestamp)
    {
      it1 = timestamps_.erase(it1);
      it2 = uvs_.erase(it2);
      it3 = bearings_.erase(it3);
    }
    else
    {
      break;
    }
  }
  return timestamps_.empty();
}
void Tracking::UpdateLandmarkByOdom(const TrackingMeasurement &measurement, const double weight, const Eigen::Vector3d &hit_pw, OctoTree *hit_octo)
{
  std::lock_guard<std::mutex> lock(mtx_);
  landmark_timestamps_.emplace_back(measurement.timestamp);
  landmark_uvs_.emplace_back(measurement.uv);
  landmark_bearings_.emplace_back(measurement.bearing);
  landmark_pws_.emplace_back(hit_pw);
  landmark_octoptrs_.emplace_back(hit_octo);
  landmark_weights_.emplace_back(weight);
  UpdateLandmarkEstimate(landmark_octoptrs_, landmark_weights_, landmark_pws_, freeze_flag_, landmark_pw_, has_landmark_, landmark_nums_);
}
bool Tracking::GetVisualFactorByOdom(const std::vector<double> &timestamps, 
    Eigen::Vector3d &pw, 
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> &bearings,
    std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> &uvs,
    double &coeff)
{
  std::lock_guard<std::mutex> lock(mtx_);
  bool has_obs{false};
  if(has_landmark_)
  {
    pw = landmark_pw_;
    coeff = landmark_nums_;
    bearings.clear(); uvs.clear();
    bearings.resize(timestamps.size(), Eigen::Vector3d::Zero());
    uvs.resize(timestamps.size(), Eigen::Vector2d::Zero());
    for(int i=0, j=0; i<timestamps.size(); i++)
    {
      for(; j<landmark_timestamps_.size(); j++)
      {
        if(timestamps[i] == landmark_timestamps_[j])
        {
          bearings[i] = landmark_bearings_[j];
          uvs[i] = landmark_uvs_[j];
          has_obs = true;
          j++;
          break;
        }
        if(timestamps[i] < landmark_timestamps_[j])
        {
          break;
        }
      }
    }
  }
  else
  {
    pw.setZero();
    coeff = -1.;
    bearings.resize(timestamps.size(), Eigen::Vector3d::Zero());
  }
  return has_obs;
}
bool Tracking::GetLandmarkObservationByOdom(double timestamp, Eigen::Vector3d &pw, TrackingMeasurement &measurement) const
{
  std::lock_guard<std::mutex> lock(mtx_);
  if(!has_landmark_)
  {
    return false;
  }

  const int idx = FindTimestampIndex(timestamps_, timestamp);
  if(idx < 0)
  {
    return false;
  }

  pw = landmark_pw_;
  measurement.timestamp = timestamps_[idx];
  measurement.uv = uvs_[idx];
  measurement.bearing = bearings_[idx];
  return true;
}
void Tracking::UpdateLandmarkByLocalBA(const TrackingMeasurement &measurement, const double weight, const Eigen::Vector3d &hit_pw, OctoTree *hit_octo)
{
  std::lock_guard<std::mutex> lock(mtx_);
  landmark_timestamps_mid_.emplace_back(measurement.timestamp);
  landmark_uvs_mid_.emplace_back(measurement.uv);
  landmark_bearings_mid_.emplace_back(measurement.bearing);
  landmark_pws_mid_.emplace_back(hit_pw);
  landmark_octoptrs_mid_.emplace_back(hit_octo);
  landmark_weights_mid_.emplace_back(weight);
  UpdateLandmarkEstimate(landmark_octoptrs_mid_, landmark_weights_mid_, landmark_pws_mid_, freeze_flag_mid_, landmark_pw_mid_, has_landmark_mid_, landmark_nums_mid_);
}
bool Tracking::GetVisualFactorByLocalBA(const std::vector<double> &timestamps, 
    Eigen::Vector3d &pw, 
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> &bearings,
    std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> &uvs,
    double &coeff)
{
  std::lock_guard<std::mutex> lock(mtx_);
  bool has_obs{false};
  if(has_landmark_)
  {
    pw = landmark_pw_;
    coeff = landmark_nums_;
    bearings.clear(); uvs.clear();
    bearings.resize(timestamps.size(), Eigen::Vector3d::Zero());
    uvs.resize(timestamps.size(), Eigen::Vector2d::Zero());
    for(int i=0, j=0; i<timestamps.size(); i++)
    {
      for(; j<landmark_timestamps_mid_.size(); j++)
      {
        if(timestamps[i] == landmark_timestamps_mid_[j])
        {
          bearings[i] = landmark_bearings_mid_[j];
          uvs[i] = landmark_uvs_mid_[j];
          has_obs = true;
          j++;
          break;
        }
        if(timestamps[i] < landmark_timestamps_mid_[j])
        {
          break;
        }
      }
    }
  }
  else
  {
    pw.setZero();
    coeff = -1.;
    bearings.resize(timestamps.size(), Eigen::Vector3d::Zero());
  }
  return has_obs;
}

size_t Tracking::GetId() const
{
  return id_;
}

void TrackingManager::AddNewTracking(size_t id, double timestamp, Eigen::Vector2d uv_dist, Eigen::Vector3d bearing)
{
  std::lock_guard<std::mutex> lck_trackings(mtx_trackings_);
  auto it = id_tracking_map_.find(id);
  if (it != id_tracking_map_.end())
  {
    it->second->AddMeasurement(timestamp, uv_dist, bearing);
    return;
  }

  std::shared_ptr<Tracking> tracking = std::make_shared<Tracking>();
  tracking->id_ = id;
  tracking->AddMeasurement(timestamp, uv_dist, bearing);
  id_tracking_map_[id] = tracking;
}

void TrackingManager::SetTrackFrame(double timestamp, std::vector<size_t> &ids)
{
  std::lock_guard<std::mutex> lck_ids(mtx_ids_);
  time_ids_map_[timestamp] = ids;
}

bool TrackingManager::GetTrackingClone(size_t id, Tracking &tracking)
{
  std::shared_ptr<Tracking> tracking_ptr;
  {
    std::lock_guard<std::mutex> lck_trackings(mtx_trackings_);
    auto it = id_tracking_map_.find(id);
    if(it == id_tracking_map_.end())
    {
      return false;
    }
    tracking_ptr = it->second;
  }
  tracking_ptr->CopyTo(tracking);
  return true;
}

bool TrackingManager::GetTrackingPtrs(double timestamp, std::vector<std::shared_ptr<Tracking>> &tracking_ptrs)
{
  tracking_ptrs.clear();
  std::vector<size_t> ids;
  {
    std::lock_guard<std::mutex> lck_ids(mtx_ids_);
    auto it = time_ids_map_.find(timestamp);
    if(it == time_ids_map_.end())
    {
      return false;
    }
    ids = it->second;
  }
  {
    std::lock_guard<std::mutex> lck_trackings(mtx_trackings_);
    tracking_ptrs.reserve(ids.size());
    for(size_t id:ids)
    {
      auto it = id_tracking_map_.find(id);
      if(it != id_tracking_map_.end())
      {
        tracking_ptrs.emplace_back(it->second);
      }
    }
  }
  return true;
}

void TrackingManager::RemoveOlderMeasurements(const double timestamp)
{
  {
    std::lock_guard<std::mutex> lck_trackings(mtx_trackings_);
    for(auto it = id_tracking_map_.begin(); it != id_tracking_map_.end();) 
    {
      if (it->second->RemoveOlderMeasurementsAndCheckEmpty(timestamp))
      {
        id_tracking_map_.erase(it++);
      } 
      else 
      {
        it++;
      }
    }
  }
  {
    std::lock_guard<std::mutex> lck_ids(mtx_ids_);
    while(!time_ids_map_.empty())
    {
      if(time_ids_map_.begin()->first <= timestamp)
      {
        time_ids_map_.erase(time_ids_map_.begin());
      }
      else
      {
        break;
      }
    }
  }
  {
    std::lock_guard<std::mutex> lck_poses(mtx_poses_);
    while(!time_pose_cam_to_world_map_.empty())
    {
      if(time_pose_cam_to_world_map_.begin()->first <= timestamp)
      {
        time_pose_cam_to_world_map_.erase(time_pose_cam_to_world_map_.begin());
      }
      else
      {
        break;
      }
    }
  }
}

void TrackingManager::AddNewOdomPose(const double timestamp, Eigen::Matrix3d rot_cam_to_world, Eigen::Vector3d pos_cam_in_world)
{
  std::lock_guard<std::mutex> lck_poses(mtx_poses_);
  time_pose_cam_to_world_map_[timestamp] = std::make_pair(rot_cam_to_world, pos_cam_in_world);
}

void TrackingManager::AddNewLocalBAPose(const double timestamp, Eigen::Matrix3d rot_cam_to_world, Eigen::Vector3d pos_cam_in_world)
{
  std::lock_guard<std::mutex> lck_poses(mtx_poses_mid_);
  time_pose_cam_to_world_mid_map_[timestamp] = std::make_pair(rot_cam_to_world, pos_cam_in_world);
}

void TrackingManager::GetSize(std::vector<int> &lengths)
{
  lengths.clear();
  {
    std::lock_guard<std::mutex> lck_trackings(mtx_trackings_);
    lengths.emplace_back(id_tracking_map_.size());
  }
  {
    std::lock_guard<std::mutex> lck_ids(mtx_ids_);
    lengths.emplace_back(time_ids_map_.size());
  }
  {
    std::lock_guard<std::mutex> lck_poses(mtx_poses_);
    lengths.emplace_back(time_pose_cam_to_world_map_.size());
  }
  {
    std::lock_guard<std::mutex> lck_poses_mid(mtx_poses_mid_);
    lengths.emplace_back(time_pose_cam_to_world_mid_map_.size());
  }
}

} // namespace slam_cam
