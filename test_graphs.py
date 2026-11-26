"""Tkinter rendering regression tests; requires a desktop session."""
import tkinter as tk
import unittest
from app import App


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.app = App(self.root)
        self.root.update()

    def tearDown(self):
        self.root.destroy()

    def coords(self, panel, series):
        return self.app.loss_canvas.coords('loss-%d-%d' % (panel,series))

    def test_identical_curves_have_separate_panels_and_shared_scales(self):
        points = [(1,.5,.6),(2,.2,.3),(3,.1,.2)]
        self.app.losses = {'ANN zero sentiment':points,'ANN + sentiment':points}
        self.app.draw_losses()
        left,right = self.coords(0,1),self.coords(1,1)
        self.assertEqual(left[1::2],right[1::2])
        self.assertTrue(max(left[::2]) < min(right[::2]))
        # Unequal epoch counts must not stretch the shorter run to fill its panel.
        self.app.losses['ANN + sentiment'] = points[:2]
        self.app.draw_losses()
        right = self.coords(1,1)
        self.assertEqual(left[1:4:2],right[1::2])
        self.assertAlmostEqual(left[2]-left[0],right[2]-right[0])

    def test_single_epoch_zero_loss_has_both_markers(self):
        self.app.losses = {name:[(1,0.,0.)] for name in ['ANN zero sentiment','ANN + sentiment']}
        self.app.draw_losses()
        for panel in [0,1]:
            self.assertEqual(self.app.loss_canvas.type('loss-%d-1'%panel),'oval')
            self.assertEqual(self.app.loss_canvas.type('loss-%d-2'%panel),'rectangle')

    def test_resize_redraws_without_new_losses(self):
        self.app.losses = {'ANN zero sentiment':[(1,.5,.6),(2,.2,.3)]}
        self.app.draw_losses()
        before = self.coords(0,1)
        self.root.geometry('1450x950')
        self.root.update()
        after = self.coords(0,1)
        self.assertGreater(after[2],before[2])
        self.assertEqual(before[1::2],after[1::2])


if __name__=='__main__': unittest.main()
