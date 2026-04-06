from inference import InferencePipeline
import cv2




def custom_sink(prediction , video_frame):
    visualization = prediction["line_counter_visualization"]

    cars_in = prediction['gemini_detection_in']
    cars_out = prediction['gemini_detection_out']
    cv2.imshow("",visualization.numpy_image)
    cv2.waitKey(1)


    if cars_in :
        print("car in:", cars_in)
    if cars_out:
        print("car out:", cars_out)


pipeline = InferencePipeline.init_with_workflow(
    video_reference = 'demo2.mp4',
    workspace_name = 'mohamed-gamal-askar-zvg9w',
    workflow_id = 'parking-iot-management',
    on_prediction = custom_sink

)


pipeline.start()
pipeline.join()


